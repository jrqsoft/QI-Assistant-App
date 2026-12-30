/*
 * QI — Queiroz Intelligence
 * Banco de Dados do Tiozao (TiozaoDB) implementation.
 * Pure C11 + POSIX (pread, O_DIRECT, posix_fadvise, pthreads).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "qi_tdb.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ---- Utilities ---- */

uint64_t qi_fnv1a64_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= UINT64_C(0x100000001B3);
    }
    return h;
}

uint64_t qi_fnv1a64(const void *data, size_t len) {
    return qi_fnv1a64_update(UINT64_C(0xCBF29CE484222325), data, len);
}

static uint64_t qi_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static int qi_pread_full(int fd, void *buf, size_t len, uint64_t offset) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) {
            return -EIO;
        }
        done += (size_t)n;
    }
    return 0;
}

static int qi_write_full(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        done += (size_t)n;
    }
    return 0;
}

/* ---- Native TQ1_0 (Loyal 6GB) C11 Microkernel ---- */

BM_ALWAYS_INLINE float qi_fp16_to_f32_inline(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;

    if (BM_UNLIKELY(exp == 0)) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (BM_UNLIKELY(exp == 31)) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

float qi_fp16_to_f32(uint16_t h) {
    return qi_fp16_to_f32_inline(h);
}

BM_ALWAYS_INLINE int qi_tq1_0_trit(uint8_t b, int n) {
    static const uint8_t pow3[6] = { 1, 3, 9, 27, 81, 243 };
    uint8_t q = (uint8_t)(b * pow3[n]);
    return (int)(((uint16_t)q * 3u) >> 8) - 1;
}

BM_HOT void qi_dequantize_row_tq1_0(const qi_block_tq1_0_t * BM_RESTRICT x,
                                    float * BM_RESTRICT y,
                                    int64_t k) {
    const int64_t nb = k / QI_QK_K;
    for (int64_t ib = 0; ib < nb; ++ib) {
        if (BM_LIKELY(ib + 1 < nb)) {
            BM_PREFETCH_R(&x[ib + 1]);
            BM_PREFETCH_W(y + (ib + 1) * QI_QK_K);
        }
        const qi_block_tq1_0_t * BM_RESTRICT b = &x[ib];
        const float d = qi_fp16_to_f32_inline(b->d);
        float * BM_RESTRICT dst = y + ib * QI_QK_K;

        /* First 160 trits: 5 trits/byte across qs[0..31] */
        for (int n = 0; n < 5; ++n) {
            for (int l = 0; l < 32; ++l) {
                dst[n * 32 + l] = d * (float)qi_tq1_0_trit(b->qs[l], n);
            }
        }
        /* Next 80 trits: 5 trits/byte across qs[32..47] */
        for (int n = 0; n < 5; ++n) {
            for (int l = 0; l < 16; ++l) {
                dst[160 + n * 16 + l] = d * (float)qi_tq1_0_trit(b->qs[32 + l], n);
            }
        }
        /* Last 16 trits: 4 trits/byte across qh[0..3] */
        for (int n = 0; n < 4; ++n) {
            for (int l = 0; l < 4; ++l) {
                dst[240 + n * 4 + l] = d * (float)qi_tq1_0_trit(b->qh[l], n);
            }
        }
    }
}

/*
 * Leaf TQ1_0 ternary dot-product kernel (Lumina bare_metal.h discipline):
 *  - Zero BL/call inside inner loop (BM_ALWAYS_INLINE trit + fp16)
 *  - Branchless ternary accumulate (auto-vectorizes to caller-saved SIMD regs)
 *  - Explicit read prefetch of next 54B ternary block & 1KB activation slice
 */
BM_HOT float qi_dot_tq1_0_f32(const qi_block_tq1_0_t * BM_RESTRICT w,
                              const float * BM_RESTRICT x,
                              int64_t k) {
    const int64_t nb = k / QI_QK_K;
    float total = 0.0f;

    for (int64_t ib = 0; ib < nb; ++ib) {
        if (BM_LIKELY(ib + 1 < nb)) {
            BM_PREFETCH_R(&w[ib + 1]);
            BM_PREFETCH_R(x + (ib + 1) * QI_QK_K);
        }
        const qi_block_tq1_0_t * BM_RESTRICT b = &w[ib];
        const float * BM_RESTRICT xv = x + ib * QI_QK_K;
        float acc = 0.0f;

        for (int n = 0; n < 5; ++n) {
            const float * BM_RESTRICT xp = xv + n * 32;
            for (int l = 0; l < 32; ++l) {
                acc += (float)qi_tq1_0_trit(b->qs[l], n) * xp[l];
            }
        }
        for (int n = 0; n < 5; ++n) {
            const float * BM_RESTRICT xp = xv + 160 + n * 16;
            for (int l = 0; l < 16; ++l) {
                acc += (float)qi_tq1_0_trit(b->qs[32 + l], n) * xp[l];
            }
        }
        for (int n = 0; n < 4; ++n) {
            const float * BM_RESTRICT xp = xv + 240 + n * 4;
            for (int l = 0; l < 4; ++l) {
                acc += (float)qi_tq1_0_trit(b->qh[l], n) * xp[l];
            }
        }
        total += qi_fp16_to_f32_inline(b->d) * acc;
    }
    return total;
}

/* ---- Flash-as-RAM Ping-Pong Pager ---- */

typedef struct {
    void    *buf;          /* 4KB-aligned fixed RAM buffer */
    int64_t  entry_idx;    /* Currently loaded entry index, or -1 */
    bool     loading;      /* Background thread currently reading into this slot */
    bool     in_use;       /* Caller currently holds pointer to this slot */
    int      io_err;       /* Last I/O error code */
} qi_slot_t;

struct qi_flash_pager {
    int               fd;
    bool              direct_io;
    qi_tdb_header_t   hdr;
    qi_tdb_entry_t   *entries;
    char             *names_blob;
    uint32_t         *name_offsets;

    size_t            slot_bytes;
    qi_slot_t         slots[2];

    /* Async prefetch thread */
    pthread_t         io_thread;
    pthread_mutex_t   mu;
    pthread_cond_t    cv_req;
    pthread_cond_t    cv_done;
    bool              stop;
    bool              has_req;
    int               req_slot;
    uint64_t          req_entry_idx;

    /* Telemetry */
    qi_pager_stats_t  stats;
};

static int qi_pager_read_into_slot(qi_flash_pager_t *p, int slot_id, uint64_t entry_idx) {
    const qi_tdb_entry_t *e = &p->entries[entry_idx];
    size_t to_read = p->direct_io ? (size_t)e->aligned_bytes : (size_t)e->nbytes;
    if (to_read > p->slot_bytes) {
        return -ENOMEM;
    }

    uint64_t t0 = qi_now_ns();
    int rc = qi_pread_full(p->fd, p->slots[slot_id].buf, to_read, e->offset);
    uint64_t dt = qi_now_ns() - t0;

    if (rc == 0) {
        p->stats.bytes_read += to_read;
        p->stats.blocks_loaded += 1;
        p->stats.total_io_ns += dt;
    }
    return rc;
}

static void *qi_io_worker(void *arg) {
    qi_flash_pager_t *p = (qi_flash_pager_t *)arg;
    /* Pin Flash-as-RAM I/O thread to top-down core #2 (distinct L2, never CPU 0/1) */
    int cpus[2] = { -1, -1 };
    qi_bm_pick_top_down_cpus(cpus, 2);
    if (cpus[1] >= 0) {
        (void)qi_bm_pin_current_thread(cpus[1]);
    }

    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->has_req && !p->stop) {
            pthread_cond_wait(&p->cv_req, &p->mu);
        }
        if (p->stop) {
            break;
        }
        int slot_id = p->req_slot;
        uint64_t entry_idx = p->req_entry_idx;
        p->has_req = false;
        pthread_mutex_unlock(&p->mu);

        int rc = qi_pager_read_into_slot(p, slot_id, entry_idx);

        pthread_mutex_lock(&p->mu);
        p->slots[slot_id].io_err = rc;
        p->slots[slot_id].entry_idx = (rc == 0) ? (int64_t)entry_idx : -1;
        p->slots[slot_id].loading = false;
        pthread_cond_broadcast(&p->cv_done);
    }
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

int qi_pager_open(const char *tdb_path,
                  size_t slot_bytes,
                  bool try_direct_io,
                  qi_flash_pager_t **out_pager) {
    if (!tdb_path || !out_pager) return -EINVAL;

    int meta_fd = open(tdb_path, O_RDONLY);
    if (meta_fd < 0) return -errno;

    qi_tdb_header_t hdr;
    int rc = qi_pread_full(meta_fd, &hdr, sizeof(hdr), 0);
    if (rc != 0) {
        close(meta_fd);
        return rc;
    }
    if (memcmp(hdr.magic, QI_TDB_MAGIC, 8) != 0 || hdr.version != QI_TDB_VERSION) {
        close(meta_fd);
        return -EINVAL;
    }

    qi_flash_pager_t *p = (qi_flash_pager_t *)calloc(1, sizeof(*p));
    if (!p) {
        close(meta_fd);
        return -ENOMEM;
    }
    p->hdr = hdr;

    size_t table_sz = (size_t)hdr.entry_count * sizeof(qi_tdb_entry_t);
    p->entries = (qi_tdb_entry_t *)malloc(table_sz ? table_sz : 1);
    if (!p->entries) {
        close(meta_fd);
        free(p);
        return -ENOMEM;
    }
    if (table_sz > 0) {
        rc = qi_pread_full(meta_fd, p->entries, table_sz, hdr.table_offset);
        if (rc != 0) {
            close(meta_fd);
            free(p->entries);
            free(p);
            return rc;
        }
        if (qi_fnv1a64(p->entries, table_sz) != hdr.table_checksum64) {
            close(meta_fd);
            free(p->entries);
            free(p);
            return -EILSEQ;
        }
    }

    /* Optional names table between names_offset and data_offset */
    if (hdr.names_offset > 0 && hdr.data_offset > hdr.names_offset) {
        size_t names_sz = (size_t)(hdr.data_offset - hdr.names_offset);
        p->names_blob = (char *)malloc(names_sz + 1);
        p->name_offsets = (uint32_t *)calloc((size_t)hdr.entry_count + 1, sizeof(uint32_t));
        if (p->names_blob && p->name_offsets) {
            if (qi_pread_full(meta_fd, p->names_blob, names_sz, hdr.names_offset) == 0) {
                p->names_blob[names_sz] = '\0';
                size_t cur = 0;
                for (uint64_t i = 0; i < hdr.entry_count && cur < names_sz; ++i) {
                    p->name_offsets[i] = (uint32_t)cur;
                    size_t slen = strnlen(p->names_blob + cur, names_sz - cur);
                    cur += slen + 1;
                }
            }
        }
    }
    close(meta_fd);

    /* Compute required fixed slot size */
    size_t max_aligned = QI_TDB_ALIGN;
    for (uint64_t i = 0; i < hdr.entry_count; ++i) {
        if (p->entries[i].aligned_bytes > max_aligned) {
            max_aligned = (size_t)p->entries[i].aligned_bytes;
        }
    }
    if (slot_bytes == 0 || slot_bytes < max_aligned) {
        slot_bytes = max_aligned;
    }
    /* Round up to 4KB multiple */
    slot_bytes = (slot_bytes + QI_TDB_ALIGN - 1u) & ~(size_t)(QI_TDB_ALIGN - 1u);
    p->slot_bytes = slot_bytes;

    /* Open data descriptor (prefer O_DIRECT to guarantee zero page-cache bloat) */
    p->fd = -1;
    p->direct_io = false;
#ifdef O_DIRECT
    if (try_direct_io) {
        p->fd = open(tdb_path, O_RDONLY | O_DIRECT);
        if (p->fd >= 0) {
            p->direct_io = true;
        }
    }
#endif
    if (p->fd < 0) {
        p->fd = open(tdb_path, O_RDONLY);
        if (p->fd < 0) {
            rc = -errno;
            free(p->name_offsets);
            free(p->names_blob);
            free(p->entries);
            free(p);
            return rc;
        }
    }

    /* Allocate exactly 2 4KB-aligned ping-pong slots (strict RAM ceiling) */
    for (int s = 0; s < 2; ++s) {
        if (posix_memalign(&p->slots[s].buf, QI_TDB_ALIGN, slot_bytes) != 0) {
            if (s == 1) free(p->slots[0].buf);
            close(p->fd);
            free(p->name_offsets);
            free(p->names_blob);
            free(p->entries);
            free(p);
            return -ENOMEM;
        }
        p->slots[s].entry_idx = -1;
        p->slots[s].loading = false;
        p->slots[s].in_use = false;
        p->slots[s].io_err = 0;
    }

    /* Verify O_DIRECT actually works on this filesystem (some overlayfs allow open() but fail pread()) */
    if (p->direct_io && hdr.entry_count > 0) {
        ssize_t probe = pread(p->fd, p->slots[0].buf, QI_TDB_ALIGN, (off_t)p->entries[0].offset);
        if (probe < 0 && errno == EINVAL) {
            close(p->fd);
            p->fd = open(tdb_path, O_RDONLY);
            p->direct_io = false;
        }
    }

    p->stats.slot_capacity_bytes = slot_bytes;
    p->stats.total_arena_bytes   = slot_bytes * 2u;
    p->stats.direct_io_active    = p->direct_io;

    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_req, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    pthread_create(&p->io_thread, NULL, qi_io_worker, p);

    *out_pager = p;
    return 0;
}

void qi_pager_close(qi_flash_pager_t *p) {
    if (!p) return;
    pthread_mutex_lock(&p->mu);
    p->stop = true;
    pthread_cond_broadcast(&p->cv_req);
    pthread_mutex_unlock(&p->mu);
    pthread_join(p->io_thread, NULL);

    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_req);
    pthread_mutex_destroy(&p->mu);

    for (int s = 0; s < 2; ++s) {
        free(p->slots[s].buf);
    }
    if (p->fd >= 0) close(p->fd);
    free(p->name_offsets);
    free(p->names_blob);
    free(p->entries);
    free(p);
}

const qi_tdb_header_t *qi_pager_header(const qi_flash_pager_t *p) {
    return p ? &p->hdr : NULL;
}

const qi_tdb_entry_t *qi_pager_entry(const qi_flash_pager_t *p, uint64_t idx) {
    if (!p || idx >= p->hdr.entry_count) return NULL;
    return &p->entries[idx];
}

const char *qi_pager_entry_name(const qi_flash_pager_t *p, uint64_t idx) {
    if (!p || !p->names_blob || !p->name_offsets || idx >= p->hdr.entry_count) return "";
    return p->names_blob + p->name_offsets[idx];
}

int64_t qi_pager_find_key(const qi_flash_pager_t *p, uint64_t key64) {
    if (!p) return -1;
    for (uint64_t i = 0; i < p->hdr.entry_count; ++i) {
        if (p->entries[i].key64 == key64) return (int64_t)i;
    }
    return -1;
}

int qi_pager_prefetch(qi_flash_pager_t *p, uint64_t entry_idx) {
    if (!p || entry_idx >= p->hdr.entry_count) return -EINVAL;

    pthread_mutex_lock(&p->mu);
    /* Already loaded or already loading? */
    for (int s = 0; s < 2; ++s) {
        if (p->slots[s].entry_idx == (int64_t)entry_idx ||
            (p->slots[s].loading && p->req_entry_idx == entry_idx)) {
            pthread_mutex_unlock(&p->mu);
            return 0;
        }
    }

    /* Pick a free slot (not in_use and not loading) */
    int target = -1;
    for (int s = 0; s < 2; ++s) {
        if (!p->slots[s].in_use && !p->slots[s].loading) {
            target = s;
            break;
        }
    }
    if (target < 0 || p->has_req) {
        pthread_mutex_unlock(&p->mu);
        return -EBUSY;
    }

    p->slots[target].loading = true;
    p->slots[target].entry_idx = -1;
    p->req_slot = target;
    p->req_entry_idx = entry_idx;
    p->has_req = true;
    pthread_cond_signal(&p->cv_req);
    pthread_mutex_unlock(&p->mu);
    return 0;
}

int qi_pager_acquire(qi_flash_pager_t *p,
                     uint64_t entry_idx,
                     const void **out_data,
                     uint64_t *out_nbytes) {
    if (!p || !out_data || entry_idx >= p->hdr.entry_count) return -EINVAL;

    pthread_mutex_lock(&p->mu);

    /* Wait if this entry is currently being prefetched */
    for (;;) {
        for (int s = 0; s < 2; ++s) {
            if (!p->slots[s].loading && p->slots[s].entry_idx == (int64_t)entry_idx) {
                p->slots[s].in_use = true;
                p->stats.prefetch_hits += 1;
                *out_data = p->slots[s].buf;
                if (out_nbytes) *out_nbytes = p->entries[entry_idx].nbytes;
                pthread_mutex_unlock(&p->mu);
                return 0;
            }
        }
        bool any_loading = p->slots[0].loading || p->slots[1].loading;
        if (any_loading && p->req_entry_idx == entry_idx) {
            pthread_cond_wait(&p->cv_done, &p->mu);
            continue;
        }
        break;
    }

    /* Cache miss: pick a free slot (wait if both busy) */
    int target = -1;
    while (target < 0) {
        for (int s = 0; s < 2; ++s) {
            if (!p->slots[s].in_use && !p->slots[s].loading) {
                target = s;
                break;
            }
        }
        if (target < 0) {
            pthread_cond_wait(&p->cv_done, &p->mu);
        }
    }
    p->slots[target].in_use = true;
    p->slots[target].entry_idx = -1;
    pthread_mutex_unlock(&p->mu);

    int rc = qi_pager_read_into_slot(p, target, entry_idx);

    pthread_mutex_lock(&p->mu);
    if (rc == 0) {
        p->slots[target].entry_idx = (int64_t)entry_idx;
        *out_data = p->slots[target].buf;
        if (out_nbytes) *out_nbytes = p->entries[entry_idx].nbytes;
    } else {
        p->slots[target].in_use = false;
    }
    pthread_mutex_unlock(&p->mu);
    return rc;
}

void qi_pager_release(qi_flash_pager_t *p, uint64_t entry_idx) {
    if (!p || entry_idx >= p->hdr.entry_count) return;

    pthread_mutex_lock(&p->mu);
    for (int s = 0; s < 2; ++s) {
        if (p->slots[s].entry_idx == (int64_t)entry_idx && p->slots[s].in_use) {
            p->slots[s].in_use = false;
            pthread_cond_broadcast(&p->cv_done);
            break;
        }
    }
    pthread_mutex_unlock(&p->mu);

    /* If O_DIRECT wasn't available, immediately evict OS page cache to keep RAM flat */
#ifdef POSIX_FADV_DONTNEED
    if (!p->direct_io) {
        const qi_tdb_entry_t *e = &p->entries[entry_idx];
        (void)posix_fadvise(p->fd, (off_t)e->offset, (off_t)e->aligned_bytes, POSIX_FADV_DONTNEED);
    }
#endif
}

void qi_pager_get_stats(const qi_flash_pager_t *p, qi_pager_stats_t *out) {
    if (!p || !out) return;
    *out = p->stats;
}

/* ---- Self-Learning & Context Store (.tdbl) ---- */

typedef struct {
    uint64_t file_offset;
    uint64_t seq_op64;
    uint64_t bag_op64;
    uint32_t record_id;
    uint32_t prompt_len;
    uint32_t response_len;
    uint32_t correction_len;
    uint8_t  verdict;
    uint8_t  word_op_count;
    int16_t  confidence;
    uint64_t word_ops[QI_MAX_INDEX_WORDS];
} qi_learn_idx_t;

struct qi_learn_db {
    int                   fd;
    const qi_l1_table_t  *prompt_tbl;
    qi_learn_idx_t       *index;
    size_t                count;
    size_t                cap;
    uint64_t              end_offset;
};

static int qi_learn_push_idx(qi_learn_db_t *db, const qi_learn_idx_t *item) {
    if (db->count == db->cap) {
        size_t ncap = db->cap ? db->cap * 2u : 64u;
        qi_learn_idx_t *ni = (qi_learn_idx_t *)realloc(db->index, ncap * sizeof(*ni));
        if (!ni) return -ENOMEM;
        db->index = ni;
        db->cap = ncap;
    }
    db->index[db->count++] = *item;
    return 0;
}

int qi_learn_open(const char *path, const qi_l1_table_t *prompt_tbl, qi_learn_db_t **out_db) {
    if (!path || !prompt_tbl || !out_db) return -EINVAL;

    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if (fd < 0) return -errno;

    struct stat st;
    if (fstat(fd, &st) < 0) {
        int e = errno;
        close(fd);
        return -e;
    }

    qi_learn_db_t *db = (qi_learn_db_t *)calloc(1, sizeof(*db));
    if (!db) {
        close(fd);
        return -ENOMEM;
    }
    db->fd = fd;
    db->prompt_tbl = prompt_tbl;

    if (st.st_size == 0) {
        qi_learn_file_hdr_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        memcpy(hdr.magic, QI_LEARN_MAGIC, 8);
        hdr.version = QI_LEARN_VERSION;
        hdr.prompt_seed = QI_DEFAULT_SEED;
        int rc = qi_write_full(fd, &hdr, sizeof(hdr));
        if (rc != 0) {
            close(fd);
            free(db);
            return rc;
        }
        db->end_offset = sizeof(hdr);
    } else {
        qi_learn_file_hdr_t hdr;
        int rc = qi_pread_full(fd, &hdr, sizeof(hdr), 0);
        if (rc != 0 || memcmp(hdr.magic, QI_LEARN_MAGIC, 8) != 0 || hdr.version != QI_LEARN_VERSION) {
            close(fd);
            free(db);
            return rc ? rc : -EINVAL;
        }

        /* Scan append-only records into lightweight index */
        uint64_t off = sizeof(hdr);
        while (off + sizeof(qi_learn_rec_hdr_t) <= (uint64_t)st.st_size) {
            qi_learn_rec_hdr_t rh;
            if (qi_pread_full(fd, &rh, sizeof(rh), off) != 0) break;
            if (rh.word_op_count > QI_MAX_INDEX_WORDS) break;

            uint64_t words_bytes = (uint64_t)rh.word_op_count * sizeof(uint64_t);
            uint64_t text_bytes  = (uint64_t)rh.prompt_len + rh.response_len + rh.correction_len;
            uint64_t rec_total   = sizeof(rh) + words_bytes + text_bytes;
            if (off + rec_total > (uint64_t)st.st_size) break;

            qi_learn_idx_t idx;
            memset(&idx, 0, sizeof(idx));
            idx.file_offset    = off;
            idx.seq_op64       = rh.seq_op64;
            idx.bag_op64       = rh.bag_op64;
            idx.record_id      = rh.record_id;
            idx.prompt_len     = rh.prompt_len;
            idx.response_len   = rh.response_len;
            idx.correction_len = rh.correction_len;
            idx.verdict        = rh.verdict;
            idx.word_op_count  = rh.word_op_count;
            idx.confidence     = rh.confidence;

            if (words_bytes > 0) {
                if (qi_pread_full(fd, idx.word_ops, (size_t)words_bytes, off + sizeof(rh)) != 0) break;
            }
            if (qi_learn_push_idx(db, &idx) != 0) {
                qi_learn_close(db);
                return -ENOMEM;
            }
            off += rec_total;
        }
        db->end_offset = off;
    }

    *out_db = db;
    return 0;
}

void qi_learn_close(qi_learn_db_t *db) {
    if (!db) return;
    if (db->fd >= 0) close(db->fd);
    free(db->index);
    free(db);
}

uint32_t qi_learn_count(const qi_learn_db_t *db) {
    return db ? (uint32_t)db->count : 0u;
}

int qi_learn_append(qi_learn_db_t *db,
                    qi_verdict_t verdict,
                    int16_t confidence,
                    const char *prompt,
                    const char *response,
                    const char *correction,
                    uint32_t *out_record_id) {
    if (!db || !prompt) return -EINVAL;
    if (!response) response = "";
    if (!correction) correction = "";

    size_t plen = strlen(prompt);
    size_t rlen = strlen(response);
    size_t clen = strlen(correction);

    qi_prompt_sig_t sig;
    qi_prompt_analyze(db->prompt_tbl, (const uint8_t *)prompt, plen, &sig);

    qi_learn_rec_hdr_t rh;
    memset(&rh, 0, sizeof(rh));
    rh.seq_op64       = sig.seq_op64;
    rh.bag_op64       = sig.bag_op64;
    rh.timestamp_sec  = (uint64_t)time(NULL);
    rh.prompt_len     = (uint32_t)plen;
    rh.response_len   = (uint32_t)rlen;
    rh.correction_len = (uint32_t)clen;
    rh.verdict        = (uint8_t)verdict;
    rh.word_op_count  = (uint8_t)sig.word_op_count;
    rh.confidence     = confidence;
    rh.record_id      = (uint32_t)(db->count + 1u);

    uint64_t h = UINT64_C(0xCBF29CE484222325);
    h = qi_fnv1a64_update(h, sig.word_ops, sig.word_op_count * sizeof(uint64_t));
    h = qi_fnv1a64_update(h, prompt, plen);
    h = qi_fnv1a64_update(h, response, rlen);
    h = qi_fnv1a64_update(h, correction, clen);
    rh.checksum64 = h;

    if (lseek(db->fd, (off_t)db->end_offset, SEEK_SET) < 0) return -errno;
    int rc = qi_write_full(db->fd, &rh, sizeof(rh));
    if (rc == 0 && sig.word_op_count > 0) {
        rc = qi_write_full(db->fd, sig.word_ops, sig.word_op_count * sizeof(uint64_t));
    }
    if (rc == 0 && plen > 0) rc = qi_write_full(db->fd, prompt, plen);
    if (rc == 0 && rlen > 0) rc = qi_write_full(db->fd, response, rlen);
    if (rc == 0 && clen > 0) rc = qi_write_full(db->fd, correction, clen);
    if (rc != 0) return rc;

    qi_learn_idx_t idx;
    memset(&idx, 0, sizeof(idx));
    idx.file_offset    = db->end_offset;
    idx.seq_op64       = rh.seq_op64;
    idx.bag_op64       = rh.bag_op64;
    idx.record_id      = rh.record_id;
    idx.prompt_len     = rh.prompt_len;
    idx.response_len   = rh.response_len;
    idx.correction_len = rh.correction_len;
    idx.verdict        = rh.verdict;
    idx.word_op_count  = rh.word_op_count;
    idx.confidence     = rh.confidence;
    if (sig.word_op_count > 0) {
        memcpy(idx.word_ops, sig.word_ops, sig.word_op_count * sizeof(uint64_t));
    }

    rc = qi_learn_push_idx(db, &idx);
    if (rc != 0) return rc;

    db->end_offset += sizeof(rh) + (uint64_t)sig.word_op_count * sizeof(uint64_t) + plen + rlen + clen;
    if (out_record_id) *out_record_id = rh.record_id;
    return 0;
}

static int qi_learn_load_hit(qi_learn_db_t *db,
                             const qi_learn_idx_t *idx,
                             uint32_t score,
                             qi_learn_hit_t *out) {
    memset(out, 0, sizeof(*out));
    out->record_id   = idx->record_id;
    out->verdict     = (qi_verdict_t)idx->verdict;
    out->confidence  = idx->confidence;
    out->match_score = score;
    out->seq_op64    = idx->seq_op64;
    out->bag_op64    = idx->bag_op64;

    out->prompt     = (char *)malloc(idx->prompt_len + 1u);
    out->response   = (char *)malloc(idx->response_len + 1u);
    out->correction = (char *)malloc(idx->correction_len + 1u);
    if (!out->prompt || !out->response || !out->correction) {
        qi_learn_hit_free(out);
        return -ENOMEM;
    }

    uint64_t text_off = idx->file_offset + sizeof(qi_learn_rec_hdr_t)
                      + (uint64_t)idx->word_op_count * sizeof(uint64_t);

    int rc = 0;
    if (idx->prompt_len > 0) {
        rc = qi_pread_full(db->fd, out->prompt, idx->prompt_len, text_off);
    }
    out->prompt[idx->prompt_len] = '\0';
    text_off += idx->prompt_len;

    if (rc == 0 && idx->response_len > 0) {
        rc = qi_pread_full(db->fd, out->response, idx->response_len, text_off);
    }
    out->response[idx->response_len] = '\0';
    text_off += idx->response_len;

    if (rc == 0 && idx->correction_len > 0) {
        rc = qi_pread_full(db->fd, out->correction, idx->correction_len, text_off);
    }
    out->correction[idx->correction_len] = '\0';

    if (rc != 0) {
        qi_learn_hit_free(out);
        return rc;
    }
    return 0;
}

int qi_learn_lookup_exact(qi_learn_db_t *db,
                          const qi_prompt_sig_t *sig,
                          qi_learn_hit_t *out_hit) {
    if (!db || !sig || !out_hit) return -EINVAL;

    /* Walk backwards so newest judgment wins (e.g., ERRADA overrides old CERTA) */
    for (size_t i = db->count; i > 0; --i) {
        const qi_learn_idx_t *idx = &db->index[i - 1];
        if (idx->seq_op64 == sig->seq_op64) {
            if (idx->verdict == QI_VERDICT_CERTA && idx->confidence > 0) {
                int rc = qi_learn_load_hit(db, idx, 10000u, out_hit);
                return (rc == 0) ? 1 : rc;
            }
            /* Newest record for this exact opcode was ERRADA -> do not serve stale cache */
            if (idx->verdict == QI_VERDICT_ERRADA) {
                return 0;
            }
        }
    }
    return 0;
}

int qi_learn_query_contexts(qi_learn_db_t *db,
                            const qi_prompt_sig_t *sig,
                            qi_learn_hit_t *out_hits,
                            size_t max_hits,
                            size_t *out_count) {
    if (!db || !sig || !out_hits || !out_count || max_hits == 0) return -EINVAL;
    *out_count = 0;

    typedef struct { size_t idx; uint32_t score; } cand_t;
    cand_t *cands = (cand_t *)malloc((db->count ? db->count : 1u) * sizeof(cand_t));
    if (!cands) return -ENOMEM;

    size_t ncands = 0;
    for (size_t i = 0; i < db->count; ++i) {
        const qi_learn_idx_t *e = &db->index[i];
        uint32_t score = 0;
        if (e->seq_op64 == sig->seq_op64) {
            score += 10000u;
        } else if (e->bag_op64 == sig->bag_op64) {
            score += 5000u;
        }
        /* Word-opcode overlap */
        uint32_t hits = 0;
        for (uint32_t a = 0; a < sig->word_op_count; ++a) {
            for (uint8_t b = 0; b < e->word_op_count; ++b) {
                if (sig->word_ops[a] == e->word_ops[b]) {
                    hits++;
                    break;
                }
            }
        }
        score += hits * 100u;
        /* Boost antipattern corrections slightly so the model avoids repeated mistakes */
        if (score > 0 && e->verdict == QI_VERDICT_ERRADA) {
            score += 50u;
        }
        if (score > 0) {
            cands[ncands].idx = i;
            cands[ncands].score = score;
            ncands++;
        }
    }

    /* Simple partial selection sort for top-K (descending score, then newest record) */
    size_t k = (ncands < max_hits) ? ncands : max_hits;
    for (size_t i = 0; i < k; ++i) {
        size_t best = i;
        for (size_t j = i + 1; j < ncands; ++j) {
            if (cands[j].score > cands[best].score ||
                (cands[j].score == cands[best].score && cands[j].idx > cands[best].idx)) {
                best = j;
            }
        }
        if (best != i) {
            cand_t tmp = cands[i];
            cands[i] = cands[best];
            cands[best] = tmp;
        }
        int rc = qi_learn_load_hit(db, &db->index[cands[i].idx], cands[i].score, &out_hits[i]);
        if (rc != 0) {
            for (size_t m = 0; m < i; ++m) qi_learn_hit_free(&out_hits[m]);
            free(cands);
            return rc;
        }
        (*out_count)++;
    }

    free(cands);
    return 0;
}

void qi_learn_hit_free(qi_learn_hit_t *hit) {
    if (!hit) return;
    free(hit->prompt);
    free(hit->response);
    free(hit->correction);
    memset(hit, 0, sizeof(*hit));
}

static void qi_fprint_json_escaped(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"') fputs("\\\"", fp);
        else if (*p == '\\') fputs("\\\\", fp);
        else if (*p == '\n') fputs("\\n", fp);
        else if (*p == '\r') fputs("\\r", fp);
        else if (*p == '\t') fputs("\\t", fp);
        else if (*p < 0x20) fprintf(fp, "\\u%04x", *p);
        else fputc(*p, fp);
    }
    fputc('"', fp);
}

int qi_learn_export_dpo_jsonl(qi_learn_db_t *db, const char *jsonl_path, uint32_t *out_pairs) {
    if (!db || !jsonl_path) return -EINVAL;
    FILE *fp = fopen(jsonl_path, "w");
    if (!fp) return -errno;

    uint32_t pairs = 0;
    for (size_t i = 0; i < db->count; ++i) {
        const qi_learn_idx_t *e = &db->index[i];
        if (e->verdict == QI_VERDICT_ERRADA && e->correction_len > 0) {
            qi_learn_hit_t hit;
            if (qi_learn_load_hit(db, e, 0, &hit) == 0) {
                fputs("{\"seq_op64\":\"", fp);
                fprintf(fp, "%016llx", (unsigned long long)hit.seq_op64);
                fputs("\",\"prompt\":", fp);
                qi_fprint_json_escaped(fp, hit.prompt);
                fputs(",\"chosen\":", fp);
                qi_fprint_json_escaped(fp, hit.correction);
                fputs(",\"rejected\":", fp);
                qi_fprint_json_escaped(fp, hit.response);
                fputs("}\n", fp);
                qi_learn_hit_free(&hit);
                pairs++;
            }
        }
    }

    fclose(fp);
    if (out_pairs) *out_pairs = pairs;
    return 0;
}

/* ---- Honest OS RAM Measurement ---- */

int qi_read_proc_mem(qi_proc_mem_t *out) {
    if (!out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return -errno;

    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        unsigned long long val = 0;
        if (sscanf(line, "VmRSS: %llu kB", &val) == 1) out->vm_rss_kb = (uint64_t)val;
        else if (sscanf(line, "VmHWM: %llu kB", &val) == 1) out->vm_hwm_kb = (uint64_t)val;
        else if (sscanf(line, "VmSize: %llu kB", &val) == 1) out->vm_size_kb = (uint64_t)val;
    }
    fclose(fp);
    return 0;
}

/* ---- Adaptive 1/8 RAM Cache Policy & Android Anti-LMK Pressure Guard ---- */

int qi_read_sys_meminfo(qi_sys_meminfo_t *out) {
    if (!out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return -errno;

    char line[256];
    uint64_t mem_free_kb = 0;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long long val = 0;
        if (sscanf(line, "MemTotal: %llu kB", &val) == 1) {
            out->mem_total_bytes = (uint64_t)val * 1024u;
        } else if (sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
            out->mem_avail_bytes = (uint64_t)val * 1024u;
        } else if (sscanf(line, "MemFree: %llu kB", &val) == 1) {
            mem_free_kb = (uint64_t)val;
        }
    }
    fclose(fp);
    if (out->mem_avail_bytes == 0 && mem_free_kb > 0) {
        out->mem_avail_bytes = mem_free_kb * 1024u;
    }
    return (out->mem_total_bytes > 0) ? 0 : -EIO;
}

void qi_compute_ram_policy(uint64_t mem_total_bytes,
                           uint64_t mem_avail_bytes,
                           uint64_t min_cap_bytes,
                           uint64_t max_cap_bytes,
                           qi_ram_policy_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));

    if (min_cap_bytes == 0) min_cap_bytes = QI_POLICY_DEFAULT_MIN_BYTES;
    if (max_cap_bytes == 0) max_cap_bytes = QI_POLICY_DEFAULT_MAX_BYTES;
    if (max_cap_bytes < min_cap_bytes) max_cap_bytes = min_cap_bytes;

    uint64_t base = mem_total_bytes / 8u;
    if (base < min_cap_bytes) base = min_cap_bytes;
    if (base > max_cap_bytes) base = max_cap_bytes;

    /* Anti-LMK guard: halve budget progressively when MemAvailable is tight */
    uint64_t eff = base;
    uint32_t halvings = 0;
    if (mem_avail_bytes > 0) {
        while (eff > min_cap_bytes && mem_avail_bytes < eff * 2u) {
            uint64_t next = eff >> 1;
            eff = (next < min_cap_bytes) ? min_cap_bytes : next;
            halvings++;
        }
    }

    /* Round down to 4 KB alignment for O_DIRECT */
    eff &= ~(uint64_t)(QI_TDB_ALIGN - 1u);
    uint64_t slot_cap = (eff >> 1) & ~(uint64_t)(QI_TDB_ALIGN - 1u);

    out->base_budget_bytes      = base;
    out->effective_budget_bytes = eff;
    out->max_slot_bytes         = slot_cap;
    out->min_cap_bytes          = min_cap_bytes;
    out->max_cap_bytes          = max_cap_bytes;
    out->lmk_halvings           = halvings;
    out->under_pressure         = (halvings > 0) || (mem_avail_bytes > 0 && mem_avail_bytes < eff * 2u);
}

int qi_get_live_ram_policy(uint64_t min_cap_bytes,
                           uint64_t max_cap_bytes,
                           qi_ram_policy_t *out) {
    qi_sys_meminfo_t mi;
    int rc = qi_read_sys_meminfo(&mi);
    if (rc != 0) return rc;
    qi_compute_ram_policy(mi.mem_total_bytes, mi.mem_avail_bytes, min_cap_bytes, max_cap_bytes, out);
    return 0;
}
