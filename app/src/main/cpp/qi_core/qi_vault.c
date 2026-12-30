/*
 * QI — Queiroz Intelligence (v0.3)
 * qi_vault.c — Transactional Flash Vault implementation.
 * Pure C11 + POSIX, 32-bit ESP32 / FAT32 native (< 4 GiB segments, 16-byte O(1) hash).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "qi_vault.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char     magic[8];        /* "QIMAN03\0" */
    uint32_t version;         /* 3 */
    uint32_t segment_count;
    uint32_t committed_total;
    uint32_t rollover_limit;
    uint64_t reserved[5];
} qi_manifest_hdr_t;

_Static_assert(sizeof(qi_manifest_hdr_t) == 64, "qi_manifest_hdr_t must be 64 bytes");

typedef struct {
    uint32_t cursor;          /* Active staged records: [0 .. cursor-1] */
    uint32_t total;           /* Total records currently stored in staging.tdbl */
    uint32_t reserved[2];
} qi_staging_state_t;

typedef struct {
    uint32_t offset32;
    uint64_t seq_op64;
    uint64_t bag_op64;
    uint32_t prompt_len;
    uint32_t response_len;
    uint32_t correction_len;
    uint8_t  verdict;
    uint8_t  word_op_count;
    int16_t  confidence;
    uint32_t record_id;
} qi_stage_meta_t;

struct qi_vault {
    char                  dir[512];
    const qi_l1_table_t  *prompt_tbl;
    uint32_t              rollover_limit;

    /* Committed segments manifest */
    qi_seg_info_t        *segments;
    uint32_t              seg_count;
    uint32_t              seg_cap;
    uint32_t              committed_total;

    /* Cached open fd for last/active segment */
    int                   cached_seg_id;
    int                   cached_seg_fd;

    /* 16-byte O(1) open-addressed hash table (persisted to qi_master.idx) */
    qi_idx_entry_t       *ht;
    uint32_t              ht_cap;
    uint32_t              ht_count;

    /* Quarantine staging cache */
    int                   stage_fd;
    int                   stage_state_fd;
    uint32_t              stage_end_off;
    uint32_t              stage_cursor;
    uint32_t              stage_total;
    qi_stage_meta_t      *stage_meta;
    uint32_t              stage_meta_cap;
};

/* ---- Low-level I/O helpers ---- */

static int v_pread_full(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, (off_t)(off + done));
        if (n < 0) { if (errno == EINTR) continue; return -errno; }
        if (n == 0) return -EIO;
        done += (size_t)n;
    }
    return 0;
}

static int v_write_full(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) { if (errno == EINTR) continue; return -errno; }
        done += (size_t)n;
    }
    return 0;
}

static uint64_t v_numeric_timestamp(void) {
    time_t now = time(NULL);
    struct tm t;
    gmtime_r(&now, &t);
    return (uint64_t)(t.tm_year + 1900) * UINT64_C(10000000000) +
           (uint64_t)(t.tm_mon + 1)     * UINT64_C(100000000) +
           (uint64_t)t.tm_mday          * UINT64_C(1000000) +
           (uint64_t)t.tm_hour          * UINT64_C(10000) +
           (uint64_t)t.tm_min           * UINT64_C(100) +
           (uint64_t)t.tm_sec;
}

static void v_join(char *dst, size_t sz, const char *dir, const char *name) {
    snprintf(dst, sz, "%s/%s", dir, name);
}

/* ---- 16-Byte O(1) Hash Table ---- */

static inline uint32_t v_hash_slot(uint64_t seq_op64, uint32_t mask) {
    /* Fast 32-bit-friendly fold (works cleanly on ESP32 & ARM64) */
    uint32_t lo = (uint32_t)seq_op64;
    uint32_t hi = (uint32_t)(seq_op64 >> 32);
    uint32_t h  = lo ^ (hi * UINT32_C(0x9E3779B1));
    h ^= h >> 16;
    return h & mask;
}

static int v_ht_init(qi_vault_t *v, uint32_t cap) {
    if (cap < 256u) cap = 256u;
    /* Round up to power of 2 */
    uint32_t p2 = 256u;
    while (p2 < cap) p2 <<= 1;

    qi_idx_entry_t *arr = (qi_idx_entry_t *)malloc((size_t)p2 * sizeof(qi_idx_entry_t));
    if (!arr) return -ENOMEM;
    for (uint32_t i = 0; i < p2; ++i) {
        arr[i].op_lo = 0;
        arr[i].op_hi = 0;
        arr[i].segment_id = QI_VAULT_EMPTY_SEG;
        arr[i].verdict = 0;
        arr[i].flags = 0;
        arr[i].offset32 = 0;
    }
    free(v->ht);
    v->ht = arr;
    v->ht_cap = p2;
    v->ht_count = 0;
    return 0;
}

static int v_ht_upsert(qi_vault_t *v, uint64_t seq_op64, uint16_t seg_id, uint8_t verdict, uint32_t off32);

static int v_ht_grow(qi_vault_t *v) {
    uint32_t old_cap = v->ht_cap;
    qi_idx_entry_t *old = v->ht;

    uint32_t new_cap = old_cap ? (old_cap << 1) : 256u;
    qi_idx_entry_t *arr = (qi_idx_entry_t *)malloc((size_t)new_cap * sizeof(qi_idx_entry_t));
    if (!arr) return -ENOMEM;
    for (uint32_t i = 0; i < new_cap; ++i) {
        arr[i].op_lo = 0;
        arr[i].op_hi = 0;
        arr[i].segment_id = QI_VAULT_EMPTY_SEG;
        arr[i].verdict = 0;
        arr[i].flags = 0;
        arr[i].offset32 = 0;
    }
    v->ht = arr;
    v->ht_cap = new_cap;
    v->ht_count = 0;

    for (uint32_t i = 0; i < old_cap; ++i) {
        if (old[i].segment_id != QI_VAULT_EMPTY_SEG) {
            uint64_t op = ((uint64_t)old[i].op_hi << 32) | (uint64_t)old[i].op_lo;
            v_ht_upsert(v, op, old[i].segment_id, old[i].verdict, old[i].offset32);
        }
    }
    free(old);
    return 0;
}

static int v_ht_upsert(qi_vault_t *v, uint64_t seq_op64, uint16_t seg_id, uint8_t verdict, uint32_t off32) {
    if ((v->ht_count + 1u) * 2u >= v->ht_cap) {
        int rc = v_ht_grow(v);
        if (rc != 0) return rc;
    }
    uint32_t lo = (uint32_t)seq_op64;
    uint32_t hi = (uint32_t)(seq_op64 >> 32);
    uint32_t mask = v->ht_cap - 1u;
    uint32_t slot = v_hash_slot(seq_op64, mask);

    for (;;) {
        qi_idx_entry_t *e = &v->ht[slot];
        if (e->segment_id == QI_VAULT_EMPTY_SEG) {
            e->op_lo      = lo;
            e->op_hi      = hi;
            e->segment_id = seg_id;
            e->verdict    = verdict;
            e->flags      = 1u;
            e->offset32   = off32;
            v->ht_count++;
            return 0;
        }
        /* Latest commit for this exact seq_op64 overwrites older entry (ERRADA <-> CERTA) */
        if (e->op_lo == lo && e->op_hi == hi) {
            e->segment_id = seg_id;
            e->verdict    = verdict;
            e->flags      = 1u;
            e->offset32   = off32;
            return 0;
        }
        slot = (slot + 1u) & mask;
    }
}

static const qi_idx_entry_t *v_ht_find(const qi_vault_t *v, uint64_t seq_op64) {
    if (!v->ht || v->ht_cap == 0) return NULL;
    uint32_t lo = (uint32_t)seq_op64;
    uint32_t hi = (uint32_t)(seq_op64 >> 32);
    uint32_t mask = v->ht_cap - 1u;
    uint32_t slot = v_hash_slot(seq_op64, mask);

    for (uint32_t probes = 0; probes < v->ht_cap; ++probes) {
        const qi_idx_entry_t *e = &v->ht[slot];
        if (e->segment_id == QI_VAULT_EMPTY_SEG) return NULL;
        if (e->op_lo == lo && e->op_hi == hi) return e;
        slot = (slot + 1u) & mask;
    }
    return NULL;
}

static int v_save_file_atomic(const char *dir, const char *filename,
                              const void *hdr, size_t hdr_len,
                              const void *body, size_t body_len) {
    char tmp_path[640], dst_path[600];
    snprintf(tmp_path, sizeof(tmp_path), "%s/.%s.tmp.%ld", dir, filename, (long)getpid());
    v_join(dst_path, sizeof(dst_path), dir, filename);

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -errno;

    int rc = v_write_full(fd, hdr, hdr_len);
    if (rc == 0 && body_len > 0) rc = v_write_full(fd, body, body_len);
    if (rc == 0 && fsync(fd) < 0) rc = -errno;
    close(fd);

    if (rc != 0) {
        unlink(tmp_path);
        return rc;
    }
    if (rename(tmp_path, dst_path) < 0) {
        rc = -errno;
        unlink(tmp_path);
        return rc;
    }
    return 0;
}

static int v_save_index(const qi_vault_t *v) {
    size_t tbl_bytes = (size_t)v->ht_cap * sizeof(qi_idx_entry_t);
    qi_idx_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, QI_VAULT_IDX_MAGIC, 8);
    hdr.version    = QI_VAULT_VERSION;
    hdr.capacity   = v->ht_cap;
    hdr.count      = v->ht_count;
    hdr.checksum64 = qi_fnv1a64(v->ht, tbl_bytes);

    return v_save_file_atomic(v->dir, "qi_master.idx", &hdr, sizeof(hdr), v->ht, tbl_bytes);
}

static int v_load_index(qi_vault_t *v) {
    char path[600];
    v_join(path, sizeof(path), v->dir, "qi_master.idx");
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) return v_ht_init(v, 256u);
        return -errno;
    }
    qi_idx_hdr_t hdr;
    int rc = v_pread_full(fd, &hdr, sizeof(hdr), 0);
    if (rc != 0 || memcmp(hdr.magic, QI_VAULT_IDX_MAGIC, 8) != 0 || hdr.version != QI_VAULT_VERSION || hdr.capacity == 0) {
        close(fd);
        return -EINVAL;
    }
    size_t tbl_bytes = (size_t)hdr.capacity * sizeof(qi_idx_entry_t);
    qi_idx_entry_t *arr = (qi_idx_entry_t *)malloc(tbl_bytes);
    if (!arr) { close(fd); return -ENOMEM; }
    rc = v_pread_full(fd, arr, tbl_bytes, sizeof(hdr));
    close(fd);
    if (rc != 0) { free(arr); return rc; }
    if (qi_fnv1a64(arr, tbl_bytes) != hdr.checksum64) { free(arr); return -EILSEQ; }

    free(v->ht);
    v->ht = arr;
    v->ht_cap = hdr.capacity;
    v->ht_count = hdr.count;
    return 0;
}

/* ---- Manifest & Segment Management (< 4 GiB Rollover) ---- */

static int v_save_manifest(const qi_vault_t *v) {
    qi_manifest_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, QI_VAULT_MAN_MAGIC, 8);
    hdr.version         = QI_VAULT_VERSION;
    hdr.segment_count   = v->seg_count;
    hdr.committed_total = v->committed_total;
    hdr.rollover_limit  = v->rollover_limit;

    return v_save_file_atomic(v->dir, "qi_manifest.bin",
                              &hdr, sizeof(hdr),
                              v->segments, (size_t)v->seg_count * sizeof(qi_seg_info_t));
}

static int v_load_manifest(qi_vault_t *v) {
    char path[600];
    v_join(path, sizeof(path), v->dir, "qi_manifest.bin");
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) return 0;
        return -errno;
    }
    qi_manifest_hdr_t hdr;
    int rc = v_pread_full(fd, &hdr, sizeof(hdr), 0);
    if (rc != 0 || memcmp(hdr.magic, QI_VAULT_MAN_MAGIC, 8) != 0 || hdr.version != QI_VAULT_VERSION) {
        close(fd);
        return -EINVAL;
    }
    v->seg_count = hdr.segment_count;
    v->committed_total = hdr.committed_total;
    if (hdr.rollover_limit > 0 && v->rollover_limit == 0) {
        v->rollover_limit = hdr.rollover_limit;
    }
    if (v->seg_count > 0) {
        v->seg_cap = v->seg_count + 4u;
        v->segments = (qi_seg_info_t *)calloc(v->seg_cap, sizeof(qi_seg_info_t));
        if (!v->segments) { close(fd); return -ENOMEM; }
        rc = v_pread_full(fd, v->segments, (size_t)v->seg_count * sizeof(qi_seg_info_t), sizeof(hdr));
    }
    close(fd);
    return rc;
}

static int v_open_segment_fd(qi_vault_t *v, uint16_t seg_id, int flags) {
    if (seg_id >= v->seg_count) return -EINVAL;
    if (v->cached_seg_id == (int)seg_id && v->cached_seg_fd >= 0 && flags == O_RDONLY) {
        return v->cached_seg_fd;
    }
    char path[600];
    v_join(path, sizeof(path), v->dir, v->segments[seg_id].filename);
    int fd = open(path, flags, 0644);
    if (fd < 0) return -errno;
    if (flags == O_RDONLY) {
        if (v->cached_seg_fd >= 0) close(v->cached_seg_fd);
        v->cached_seg_fd = fd;
        v->cached_seg_id = (int)seg_id;
    }
    return fd;
}

static int v_create_new_segment(qi_vault_t *v) {
    if (v->seg_count >= QI_VAULT_MAX_SEGMENTS) return -ENOSPC;
    if (v->seg_count > 0) {
        v->segments[v->seg_count - 1].sealed = 1u;
    }
    if (v->seg_count == v->seg_cap) {
        uint32_t ncap = v->seg_cap ? v->seg_cap * 2u : 8u;
        qi_seg_info_t *ns = (qi_seg_info_t *)realloc(v->segments, (size_t)ncap * sizeof(qi_seg_info_t));
        if (!ns) return -ENOMEM;
        v->segments = ns;
        v->seg_cap = ncap;
    }

    uint16_t id = (uint16_t)v->seg_count;
    uint64_t ts = v_numeric_timestamp();
    /* Ensure strictly unique numeric timestamp even if multiple rollovers happen within 1 second */
    if (v->seg_count > 0 && ts <= v->segments[v->seg_count - 1].timestamp_id) {
        ts = v->segments[v->seg_count - 1].timestamp_id + 1u;
    }

    qi_seg_info_t *seg = &v->segments[id];
    memset(seg, 0, sizeof(*seg));
    seg->segment_id   = id;
    seg->sealed       = 0;
    seg->timestamp_id = ts;
    snprintf(seg->filename, sizeof(seg->filename), "%014llu.tdbl", (unsigned long long)ts);

    char path[600];
    v_join(path, sizeof(path), v->dir, seg->filename);
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -errno;

    qi_learn_file_hdr_t fhdr;
    memset(&fhdr, 0, sizeof(fhdr));
    memcpy(fhdr.magic, QI_LEARN_MAGIC, 8);
    fhdr.version     = QI_LEARN_VERSION;
    fhdr.prompt_seed = QI_DEFAULT_SEED;
    int rc = v_write_full(fd, &fhdr, sizeof(fhdr));
    close(fd);
    if (rc != 0) return rc;

    seg->byte_size = (uint32_t)sizeof(fhdr);
    seg->record_count = 0;
    v->seg_count++;
    return 0;
}

/* ---- Staging Cache (staging.tdbl + staging.state) ---- */

static int v_save_stage_state(const qi_vault_t *v) {
    if (v->stage_state_fd < 0) return -EBADF;
    qi_staging_state_t st;
    memset(&st, 0, sizeof(st));
    st.cursor = v->stage_cursor;
    st.total  = v->stage_total;
    const uint8_t *p = (const uint8_t *)&st;
    size_t done = 0;
    while (done < sizeof(st)) {
        ssize_t n = pwrite(v->stage_state_fd, p + done, sizeof(st) - done, (off_t)done);
        if (n < 0) { if (errno == EINTR) continue; return -errno; }
        done += (size_t)n;
    }
    return 0;
}

static int v_push_stage_meta(qi_vault_t *v, const qi_stage_meta_t *m) {
    if (v->stage_total == v->stage_meta_cap) {
        uint32_t ncap = v->stage_meta_cap ? v->stage_meta_cap * 2u : 32u;
        qi_stage_meta_t *nm = (qi_stage_meta_t *)realloc(v->stage_meta, (size_t)ncap * sizeof(*nm));
        if (!nm) return -ENOMEM;
        v->stage_meta = nm;
        v->stage_meta_cap = ncap;
    }
    v->stage_meta[v->stage_total++] = *m;
    return 0;
}

static int v_open_staging(qi_vault_t *v) {
    char spath[600], stpath[600];
    v_join(spath,  sizeof(spath),  v->dir, "staging.tdbl");
    v_join(stpath, sizeof(stpath), v->dir, "staging.state");

    int fd = open(spath, O_RDWR | O_CREAT, 0644);
    if (fd < 0) return -errno;
    v->stage_fd = fd;

    int sfd = open(stpath, O_RDWR | O_CREAT, 0644);
    if (sfd < 0) return -errno;
    v->stage_state_fd = sfd;

    struct stat st;
    if (fstat(fd, &st) < 0) return -errno;

    if (st.st_size == 0) {
        qi_learn_file_hdr_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        memcpy(hdr.magic, QI_LEARN_MAGIC, 8);
        hdr.version = QI_LEARN_VERSION;
        hdr.prompt_seed = QI_DEFAULT_SEED;
        int rc = v_write_full(fd, &hdr, sizeof(hdr));
        if (rc != 0) return rc;
        v->stage_end_off = (uint32_t)sizeof(hdr);
        v->stage_cursor = 0;
        v->stage_total = 0;
        return v_save_stage_state(v);
    }

    uint32_t off = (uint32_t)sizeof(qi_learn_file_hdr_t);
    while ((uint64_t)off + sizeof(qi_learn_rec_hdr_t) <= (uint64_t)st.st_size) {
        qi_learn_rec_hdr_t rh;
        if (v_pread_full(fd, &rh, sizeof(rh), off) != 0) break;
        if (rh.word_op_count > QI_MAX_INDEX_WORDS) break;
        uint32_t rec_sz = (uint32_t)(sizeof(rh) +
                          (size_t)rh.word_op_count * sizeof(uint64_t) +
                          rh.prompt_len + rh.response_len + rh.correction_len);
        if ((uint64_t)off + rec_sz > (uint64_t)st.st_size) break;

        qi_stage_meta_t m;
        m.offset32       = off;
        m.seq_op64       = rh.seq_op64;
        m.bag_op64       = rh.bag_op64;
        m.prompt_len     = rh.prompt_len;
        m.response_len   = rh.response_len;
        m.correction_len = rh.correction_len;
        m.verdict        = rh.verdict;
        m.word_op_count  = rh.word_op_count;
        m.confidence     = rh.confidence;
        m.record_id      = rh.record_id;
        if (v_push_stage_meta(v, &m) != 0) return -ENOMEM;
        off += rec_sz;
    }
    v->stage_end_off = off;
    v->stage_cursor = v->stage_total;

    qi_staging_state_t ss;
    if (v_pread_full(sfd, &ss, sizeof(ss), 0) == 0 && ss.cursor <= v->stage_total) {
        v->stage_cursor = ss.cursor;
    }
    return 0;
}

static int v_read_record_hit(int fd, uint32_t off32, uint32_t score, qi_learn_hit_t *out) {
    qi_learn_rec_hdr_t rh;
    int rc = v_pread_full(fd, &rh, sizeof(rh), off32);
    if (rc != 0) return rc;

    memset(out, 0, sizeof(*out));
    out->record_id   = rh.record_id;
    out->verdict     = (qi_verdict_t)rh.verdict;
    out->confidence  = rh.confidence;
    out->match_score = score;
    out->seq_op64    = rh.seq_op64;
    out->bag_op64    = rh.bag_op64;

    out->prompt     = (char *)malloc(rh.prompt_len + 1u);
    out->response   = (char *)malloc(rh.response_len + 1u);
    out->correction = (char *)malloc(rh.correction_len + 1u);
    if (!out->prompt || !out->response || !out->correction) {
        qi_learn_hit_free(out);
        return -ENOMEM;
    }

    uint64_t pos = (uint64_t)off32 + sizeof(rh) + (uint64_t)rh.word_op_count * sizeof(uint64_t);
    if (rh.prompt_len > 0) rc = v_pread_full(fd, out->prompt, rh.prompt_len, pos);
    out->prompt[rh.prompt_len] = '\0';
    pos += rh.prompt_len;

    if (rc == 0 && rh.response_len > 0) rc = v_pread_full(fd, out->response, rh.response_len, pos);
    out->response[rh.response_len] = '\0';
    pos += rh.response_len;

    if (rc == 0 && rh.correction_len > 0) rc = v_pread_full(fd, out->correction, rh.correction_len, pos);
    out->correction[rh.correction_len] = '\0';

    if (rc != 0) {
        qi_learn_hit_free(out);
        return rc;
    }
    return 0;
}

/* ---- Public API ---- */

int qi_vault_open(const char *vault_dir,
                  const qi_l1_table_t *prompt_tbl,
                  uint32_t rollover_bytes,
                  qi_vault_t **out_vault) {
    if (!vault_dir || !prompt_tbl || !out_vault) return -EINVAL;

    if (mkdir(vault_dir, 0755) < 0 && errno != EEXIST) return -errno;

    qi_vault_t *v = (qi_vault_t *)calloc(1, sizeof(*v));
    if (!v) return -ENOMEM;
    snprintf(v->dir, sizeof(v->dir), "%s", vault_dir);
    v->prompt_tbl     = prompt_tbl;
    v->rollover_limit = rollover_bytes;
    v->cached_seg_id  = -1;
    v->cached_seg_fd  = -1;
    v->stage_fd       = -1;
    v->stage_state_fd = -1;

    int rc = v_load_manifest(v);
    if (rc == 0) {
        if (v->rollover_limit == 0) v->rollover_limit = QI_VAULT_DEFAULT_ROLLOVER;
        rc = v_load_index(v);
    }
    if (rc == 0) rc = v_open_staging(v);

    if (rc != 0) {
        qi_vault_close(v);
        return rc;
    }
    *out_vault = v;
    return 0;
}

void qi_vault_close(qi_vault_t *v) {
    if (!v) return;
    if (v->cached_seg_fd >= 0) close(v->cached_seg_fd);
    if (v->stage_fd >= 0) close(v->stage_fd);
    if (v->stage_state_fd >= 0) close(v->stage_state_fd);
    free(v->segments);
    free(v->ht);
    free(v->stage_meta);
    free(v);
}

int qi_vault_stage(qi_vault_t *v,
                   qi_verdict_t verdict,
                   int16_t confidence,
                   const char *prompt,
                   const char *response,
                   const char *correction,
                   uint32_t *out_stage_pos) {
    if (!v || !prompt) return -EINVAL;
    if (!response) response = "";
    if (!correction) correction = "";

    /* If user undid some records and now stages a new one, truncate obsolete redo tail */
    if (v->stage_cursor < v->stage_total) {
        uint32_t new_end = (v->stage_cursor == 0)
            ? (uint32_t)sizeof(qi_learn_file_hdr_t)
            : v->stage_meta[v->stage_cursor].offset32;
        if (ftruncate(v->stage_fd, (off_t)new_end) < 0) return -errno;
        v->stage_end_off = new_end;
        v->stage_total   = v->stage_cursor;
    }

    size_t plen = strlen(prompt), rlen = strlen(response), clen = strlen(correction);
    qi_prompt_sig_t sig;
    qi_prompt_analyze(v->prompt_tbl, (const uint8_t *)prompt, plen, &sig);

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
    rh.record_id      = v->stage_total + 1u;

    uint64_t h = UINT64_C(0xCBF29CE484222325);
    h = qi_fnv1a64_update(h, sig.word_ops, sig.word_op_count * sizeof(uint64_t));
    h = qi_fnv1a64_update(h, prompt, plen);
    h = qi_fnv1a64_update(h, response, rlen);
    h = qi_fnv1a64_update(h, correction, clen);
    rh.checksum64 = h;

    if (lseek(v->stage_fd, (off_t)v->stage_end_off, SEEK_SET) < 0) return -errno;
    int rc = v_write_full(v->stage_fd, &rh, sizeof(rh));
    if (rc == 0 && sig.word_op_count > 0)
        rc = v_write_full(v->stage_fd, sig.word_ops, sig.word_op_count * sizeof(uint64_t));
    if (rc == 0 && plen > 0) rc = v_write_full(v->stage_fd, prompt, plen);
    if (rc == 0 && rlen > 0) rc = v_write_full(v->stage_fd, response, rlen);
    if (rc == 0 && clen > 0) rc = v_write_full(v->stage_fd, correction, clen);
    if (rc != 0) return rc;

    qi_stage_meta_t m;
    m.offset32       = v->stage_end_off;
    m.seq_op64       = rh.seq_op64;
    m.bag_op64       = rh.bag_op64;
    m.prompt_len     = rh.prompt_len;
    m.response_len   = rh.response_len;
    m.correction_len = rh.correction_len;
    m.verdict        = rh.verdict;
    m.word_op_count  = rh.word_op_count;
    m.confidence     = rh.confidence;
    m.record_id      = rh.record_id;
    rc = v_push_stage_meta(v, &m);
    if (rc != 0) return rc;

    v->stage_end_off += (uint32_t)(sizeof(rh) + (size_t)sig.word_op_count * sizeof(uint64_t) + plen + rlen + clen);
    v->stage_cursor   = v->stage_total;
    rc = v_save_stage_state(v);
    if (out_stage_pos) *out_stage_pos = v->stage_cursor;
    return rc;
}

int qi_vault_undo(qi_vault_t *v, uint32_t *out_new_cursor) {
    if (!v) return -EINVAL;
    if (v->stage_cursor > 0) v->stage_cursor--;
    if (out_new_cursor) *out_new_cursor = v->stage_cursor;
    return v_save_stage_state(v);
}

int qi_vault_redo(qi_vault_t *v, uint32_t *out_new_cursor) {
    if (!v) return -EINVAL;
    if (v->stage_cursor < v->stage_total) v->stage_cursor++;
    if (out_new_cursor) *out_new_cursor = v->stage_cursor;
    return v_save_stage_state(v);
}

int qi_vault_discard(qi_vault_t *v) {
    if (!v) return -EINVAL;
    uint32_t hdr_sz = (uint32_t)sizeof(qi_learn_file_hdr_t);
    if (ftruncate(v->stage_fd, (off_t)hdr_sz) < 0) return -errno;
    v->stage_end_off = hdr_sz;
    v->stage_cursor  = 0;
    v->stage_total   = 0;
    return v_save_stage_state(v);
}

int qi_vault_commit(qi_vault_t *v, uint32_t *out_committed) {
    if (!v) return -EINVAL;
    if (out_committed) *out_committed = 0;
    if (v->stage_cursor == 0) return 0;

    if (v->seg_count == 0 || v->segments[v->seg_count - 1].sealed) {
        int rc = v_create_new_segment(v);
        if (rc != 0) return rc;
    }

    uint16_t seg_id = (uint16_t)(v->seg_count - 1u);
    int seg_fd = v_open_segment_fd(v, seg_id, O_RDWR);
    if (seg_fd < 0) return seg_fd;

    uint32_t committed = 0;
    uint8_t *copy_buf = NULL;
    size_t copy_cap = 0;

    for (uint32_t i = 0; i < v->stage_cursor; ++i) {
        const qi_stage_meta_t *m = &v->stage_meta[i];
        uint32_t rec_sz = (uint32_t)(sizeof(qi_learn_rec_hdr_t) +
                          (size_t)m->word_op_count * sizeof(uint64_t) +
                          m->prompt_len + m->response_len + m->correction_len);

        /* Automatic contiguous rollover before hitting 4 GiB (FAT32 / ESP32 uint32_t limit) */
        if ((uint64_t)v->segments[seg_id].byte_size + rec_sz > (uint64_t)v->rollover_limit &&
            v->segments[seg_id].record_count > 0) {
            fsync(seg_fd);
            close(seg_fd);
            int rc = v_create_new_segment(v);
            if (rc != 0) { free(copy_buf); return rc; }
            seg_id = (uint16_t)(v->seg_count - 1u);
            seg_fd = v_open_segment_fd(v, seg_id, O_RDWR);
            if (seg_fd < 0) { free(copy_buf); return seg_fd; }
        }

        if (rec_sz > copy_cap) {
            uint8_t *nb = (uint8_t *)realloc(copy_buf, rec_sz);
            if (!nb) { close(seg_fd); free(copy_buf); return -ENOMEM; }
            copy_buf = nb;
            copy_cap = rec_sz;
        }

        int rc = v_pread_full(v->stage_fd, copy_buf, rec_sz, m->offset32);
        if (rc != 0) { close(seg_fd); free(copy_buf); return rc; }

        /* Assign global sequential record_id in main vault */
        qi_learn_rec_hdr_t *rh = (qi_learn_rec_hdr_t *)copy_buf;
        rh->record_id = ++v->committed_total;

        uint32_t write_off32 = v->segments[seg_id].byte_size;
        if (lseek(seg_fd, (off_t)write_off32, SEEK_SET) < 0) {
            int e = -errno; close(seg_fd); free(copy_buf); return e;
        }
        rc = v_write_full(seg_fd, copy_buf, rec_sz);
        if (rc != 0) { close(seg_fd); free(copy_buf); return rc; }

        v->segments[seg_id].byte_size    += rec_sz;
        v->segments[seg_id].record_count += 1u;

        /* Update 16-byte O(1) hash index */
        rc = v_ht_upsert(v, m->seq_op64, seg_id, m->verdict, write_off32);
        if (rc != 0) { close(seg_fd); free(copy_buf); return rc; }
        committed++;
    }

    fsync(seg_fd);
    close(seg_fd);
    free(copy_buf);

    /* Invalidate read cache fd in case active segment grew */
    if (v->cached_seg_fd >= 0) {
        close(v->cached_seg_fd);
        v->cached_seg_fd = -1;
        v->cached_seg_id = -1;
    }

    int rc = v_save_manifest(v);
    if (rc == 0) rc = v_save_index(v);
    if (rc == 0) rc = qi_vault_discard(v);
    if (out_committed) *out_committed = committed;
    return rc;
}

int qi_vault_lookup_exact(qi_vault_t *v,
                          const qi_prompt_sig_t *sig,
                          bool include_staging,
                          qi_learn_hit_t *out_hit) {
    if (!v || !sig || !out_hit) return -EINVAL;

    /* 1. Check active quarantine staging [0 .. stage_cursor-1] backwards (newest wins) */
    if (include_staging && v->stage_cursor > 0) {
        for (uint32_t i = v->stage_cursor; i > 0; --i) {
            const qi_stage_meta_t *m = &v->stage_meta[i - 1u];
            if (m->seq_op64 == sig->seq_op64) {
                if (m->verdict == QI_VERDICT_CERTA && m->confidence > 0) {
                    int rc = v_read_record_hit(v->stage_fd, m->offset32, 10000u, out_hit);
                    return (rc == 0) ? 1 : rc;
                }
                if (m->verdict == QI_VERDICT_ERRADA) return 0;
            }
        }
    }

    /* 2. O(1) probe in 16-byte qi_master.idx -> direct uint32_t pread in segment! */
    const qi_idx_entry_t *e = v_ht_find(v, sig->seq_op64);
    if (!e || e->verdict != QI_VERDICT_CERTA) return 0;

    int fd = v_open_segment_fd(v, e->segment_id, O_RDONLY);
    if (fd < 0) return fd;

    int rc = v_read_record_hit(fd, e->offset32, 10000u, out_hit);
    return (rc == 0) ? 1 : rc;
}

void qi_vault_get_status(const qi_vault_t *v, qi_vault_status_t *out) {
    if (!v || !out) return;
    memset(out, 0, sizeof(*out));
    out->segment_count        = v->seg_count;
    out->committed_records    = v->committed_total;
    out->hash_capacity        = v->ht_cap;
    out->rollover_limit_bytes = v->rollover_limit;
    out->staging_total        = v->stage_total;
    out->staging_cursor       = v->stage_cursor;
    if (v->seg_count > 0) {
        const qi_seg_info_t *cur = &v->segments[v->seg_count - 1u];
        out->active_seg_bytes = cur->byte_size;
        snprintf(out->active_seg_name, sizeof(out->active_seg_name), "%s", cur->filename);
    }
}
