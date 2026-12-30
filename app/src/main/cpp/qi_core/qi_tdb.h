/*
 * QI — Queiroz Intelligence
 * Banco de Dados do Tiozao (TiozaoDB):
 *   1. Weight Store (.tdb): 64-bit addressed, 4KB-aligned sequential flash store
 *      with fixed-RAM ping-pong double buffering (O_DIRECT + POSIX_FADV_DONTNEED).
 *   2. Learning Store (.tdbl): Writable append-only knowledge & feedback partition
 *      (CERTA / ERRADA / CONTEXTO) indexed by qi_prompt_opcode64 for instant
 *      exact hits, dynamic context retrieval, and DPO preference export.
 *   3. Native TQ1_0 (Loyal 6GB ternary) C11 dequant + dot-product microkernel.
 */

#ifndef QI_TDB_H
#define QI_TDB_H

#include "qi_prompt.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_TDB_MAGIC          "QITDB01"
#define QI_TDB_VERSION        1u
#define QI_TDB_ALIGN          4096u

#define QI_TDB_FLAG_HADAMARD_EXPLICIT_POST  (1u << 0)
#define QI_TDB_FLAG_MOE_SPARSE              (1u << 1)

#define QI_TENSOR_FLAG_HADAMARD_POST        (1u << 0)
#define QI_TENSOR_FLAG_HOT_PIN              (1u << 1)

/* Standard ggml_type IDs relevant to Loyal 6GB & GGUF */
#define QI_GGML_TYPE_F32      0u
#define QI_GGML_TYPE_F16      1u
#define QI_GGML_TYPE_Q4_0     2u
#define QI_GGML_TYPE_Q8_0     8u
#define QI_GGML_TYPE_BF16     30u
#define QI_GGML_TYPE_TQ1_0    34u
#define QI_GGML_TYPE_TQ2_0    35u

/* 64-byte cache-line aligned file header */
typedef struct {
    char     magic[8];          /* "QITDB01\0" */
    uint32_t version;           /* 1 */
    uint32_t flags;             /* QI_TDB_FLAG_* */
    uint64_t entry_count;       /* Number of tensor blocks */
    uint64_t table_offset;      /* Byte offset of qi_tdb_entry_t[entry_count] */
    uint64_t names_offset;      /* Byte offset of packed tensor names table */
    uint64_t data_offset;       /* 4KB-aligned start of tensor payloads */
    uint64_t total_params;      /* Total parameter count (64-bit addressable) */
    uint64_t table_checksum64;  /* FNV-1a 64-bit checksum of descriptor table */
} qi_tdb_header_t;

/* 64-byte cache-line aligned tensor/block descriptor (2^64 sparse key space) */
typedef struct {
    uint64_t key64;             /* Unique 64-bit block key (FNV-1a of name) */
    uint64_t offset;            /* 4KB-aligned offset in .tdb file */
    uint64_t nbytes;            /* Exact payload byte size */
    uint64_t aligned_bytes;     /* Padded to 4KB multiple for O_DIRECT */
    uint64_t checksum64;        /* FNV-1a 64-bit payload checksum */
    int32_t  layer_id;          /* -1 = global (embd/norm/head), 0..N-1 = layer */
    int32_t  expert_id;         /* -1 = dense, 0..E-1 = MoE expert */
    uint32_t ggml_type;         /* QI_GGML_TYPE_* */
    uint32_t flags;             /* QI_TENSOR_FLAG_* */
    uint32_t ne0;               /* Inner dimension (columns / K) */
    uint32_t ne1;               /* Outer dimension (rows / N) */
} qi_tdb_entry_t;

_Static_assert(sizeof(qi_tdb_header_t) == 64, "qi_tdb_header_t must be 64 bytes");
_Static_assert(sizeof(qi_tdb_entry_t)  == 64, "qi_tdb_entry_t must be 64 bytes");

/* FNV-1a 64-bit hash (matches QCloudOS convention) */
uint64_t qi_fnv1a64(const void *data, size_t len);
uint64_t qi_fnv1a64_update(uint64_t h, const void *data, size_t len);

/* ---- Flash-as-RAM Weight Pager (Ping-Pong Double Buffering) ---- */

typedef struct qi_flash_pager qi_flash_pager_t;

typedef struct {
    uint64_t bytes_read;
    uint64_t blocks_loaded;
    uint64_t prefetch_hits;
    uint64_t total_io_ns;
    size_t   slot_capacity_bytes;
    size_t   total_arena_bytes;   /* 2 * slot_capacity_bytes */
    bool     direct_io_active;    /* true if O_DIRECT succeeded */
} qi_pager_stats_t;

/*
 * Opens a .tdb weight file and allocates a STRICTLY FIXED RAM arena
 * consisting of 2 aligned ping-pong slots.
 * If slot_bytes == 0, auto-sizes to the largest tensor's aligned_bytes
 * (capped if max_slot_bytes > 0).
 */
int qi_pager_open(const char *tdb_path,
                  size_t slot_bytes,
                  bool try_direct_io,
                  qi_flash_pager_t **out_pager);

void qi_pager_close(qi_flash_pager_t *pager);

const qi_tdb_header_t *qi_pager_header(const qi_flash_pager_t *pager);
const qi_tdb_entry_t  *qi_pager_entry(const qi_flash_pager_t *pager, uint64_t idx);
const char            *qi_pager_entry_name(const qi_flash_pager_t *pager, uint64_t idx);
int64_t                qi_pager_find_key(const qi_flash_pager_t *pager, uint64_t key64);

/* Schedule asynchronous flash read of entry_idx into the background slot. */
int qi_pager_prefetch(qi_flash_pager_t *pager, uint64_t entry_idx);

/* Acquire pointer to entry_idx in the fixed RAM arena (waits if prefetching). */
int qi_pager_acquire(qi_flash_pager_t *pager,
                     uint64_t entry_idx,
                     const void **out_data,
                     uint64_t *out_nbytes);

/* Release active block (advises kernel to drop page cache if non-O_DIRECT). */
void qi_pager_release(qi_flash_pager_t *pager, uint64_t entry_idx);

void qi_pager_get_stats(const qi_flash_pager_t *pager, qi_pager_stats_t *out);

/* ---- Native TQ1_0 (Loyal 6GB ternary) C11 Microkernel ---- */

#define QI_QK_K 256

/* Exact ggml block_tq1_0 layout (54 bytes per 256 ternary weights = 1.6875 bpw) */
typedef struct __attribute__((packed)) {
    uint8_t  qs[48]; /* 5 trits/byte * 32 + 5 trits/byte * 16 = 240 trits */
    uint8_t  qh[4];  /* 4 trits/byte * 4 = 16 trits */
    uint16_t d;      /* IEEE 754 fp16 scale */
} qi_block_tq1_0_t;

_Static_assert(sizeof(qi_block_tq1_0_t) == 54, "qi_block_tq1_0_t must be 54 bytes");

float qi_fp16_to_f32(uint16_t h);
void  qi_dequantize_row_tq1_0(const qi_block_tq1_0_t *x, float *y, int64_t k);
float qi_dot_tq1_0_f32(const qi_block_tq1_0_t *w, const float *x, int64_t k);

/* ---- Self-Learning & Context Store (.tdbl) ---- */

#define QI_LEARN_MAGIC       "QILRN01"
#define QI_LEARN_VERSION     1u

typedef enum {
    QI_VERDICT_CERTA    = 1, /* Validated correct answer -> cache hit + reinforce */
    QI_VERDICT_ERRADA   = 2, /* Wrong answer + correction -> negative antipattern */
    QI_VERDICT_CONTEXTO = 3  /* AI-synthesized new reusable context/rule */
} qi_verdict_t;

typedef struct {
    char     magic[8];       /* "QILRN01\0" */
    uint32_t version;        /* 1 */
    uint32_t _pad;
    uint64_t prompt_seed;    /* QI_DEFAULT_SEED */
    uint64_t reserved[5];
} qi_learn_file_hdr_t;

_Static_assert(sizeof(qi_learn_file_hdr_t) == 64, "qi_learn_file_hdr_t must be 64 bytes");

typedef struct {
    uint64_t seq_op64;
    uint64_t bag_op64;
    uint64_t timestamp_sec;
    uint64_t checksum64;
    uint32_t prompt_len;
    uint32_t response_len;
    uint32_t correction_len;
    uint8_t  verdict;        /* qi_verdict_t */
    uint8_t  word_op_count;  /* 0..QI_MAX_INDEX_WORDS */
    int16_t  confidence;     /* positive for CERTA/CONTEXTO, negative for ERRADA */
    uint32_t record_id;
    uint32_t reserved[3];
} qi_learn_rec_hdr_t;

_Static_assert(sizeof(qi_learn_rec_hdr_t) == 64, "qi_learn_rec_hdr_t must be 64 bytes");

typedef struct {
    uint32_t     record_id;
    qi_verdict_t verdict;
    int16_t      confidence;
    uint32_t     match_score;  /* Exact = 10000, Bag = 5000, Word overlap = 100*hits */
    uint64_t     seq_op64;
    uint64_t     bag_op64;
    char        *prompt;       /* Heap-allocated copy; free with qi_learn_hit_free */
    char        *response;
    char        *correction;
} qi_learn_hit_t;

typedef struct qi_learn_db qi_learn_db_t;

int  qi_learn_open(const char *path, const qi_l1_table_t *prompt_tbl, qi_learn_db_t **out_db);
void qi_learn_close(qi_learn_db_t *db);
uint32_t qi_learn_count(const qi_learn_db_t *db);

/* Record a CERTA, ERRADA (+ correction), or AI-created CONTEXTO directly to flash. */
int qi_learn_append(qi_learn_db_t *db,
                    qi_verdict_t verdict,
                    int16_t confidence,
                    const char *prompt,
                    const char *response,
                    const char *correction,
                    uint32_t *out_record_id);

/*
 * Fast-path O(1)-style exact lookup by seq_op64.
 * Returns 1 if a validated CERTA answer exists (and wasn't superseded by ERRADA),
 * 0 if miss, < 0 on error.
 */
int qi_learn_lookup_exact(qi_learn_db_t *db,
                          const qi_prompt_sig_t *sig,
                          qi_learn_hit_t *out_hit);

/*
 * Retrieves top-K relevant learned contexts (CERTA, CONTEXTO, and ERRADA antipatterns)
 * ranked by bag_op64 match + word_op overlap + recency/confidence.
 */
int qi_learn_query_contexts(qi_learn_db_t *db,
                            const qi_prompt_sig_t *sig,
                            qi_learn_hit_t *out_hits,
                            size_t max_hits,
                            size_t *out_count);

void qi_learn_hit_free(qi_learn_hit_t *hit);

/* Export CERTA/ERRADA pairs to JSONL (chosen/rejected) for future local LoRA/DPO. */
int qi_learn_export_dpo_jsonl(qi_learn_db_t *db, const char *jsonl_path, uint32_t *out_pairs);

/* ---- Honest OS RAM Measurement (/proc/self/status) ---- */

typedef struct {
    uint64_t vm_rss_kb;   /* Current resident RAM in KiB */
    uint64_t vm_hwm_kb;   /* Peak resident RAM (High Water Mark) in KiB */
    uint64_t vm_size_kb;  /* Virtual address space in KiB */
} qi_proc_mem_t;

int qi_read_proc_mem(qi_proc_mem_t *out);

/* ---- Adaptive 1/8 RAM Cache Policy & Android Anti-LMK Pressure Guard ---- */

#define QI_POLICY_DEFAULT_MIN_BYTES  (UINT64_C(32)   << 20) /*   32 MiB floor */
#define QI_POLICY_DEFAULT_MAX_BYTES  (UINT64_C(1536) << 20) /* 1536 MiB (1.5 GiB) ceiling */

typedef struct {
    uint64_t mem_total_bytes;
    uint64_t mem_avail_bytes;
} qi_sys_meminfo_t;

typedef struct {
    uint64_t base_budget_bytes;      /* clamp(mem_total / 8, min_cap, max_cap) */
    uint64_t effective_budget_bytes; /* After anti-LMK halving under memory pressure */
    uint64_t max_slot_bytes;         /* Ceiling per ping-pong slot = effective_budget / 2 */
    uint64_t min_cap_bytes;
    uint64_t max_cap_bytes;
    uint32_t lmk_halvings;           /* Number of times budget halved due to low MemAvailable */
    bool     under_pressure;
} qi_ram_policy_t;

/* Reads MemTotal and MemAvailable from /proc/meminfo. */
int qi_read_sys_meminfo(qi_sys_meminfo_t *out);

/*
 * Pure deterministic policy calculator (on-demand ceiling, NOT upfront boot allocation):
 *   base = clamp(mem_total / 8, min_cap, max_cap)
 *   while (mem_avail > 0 && mem_avail < effective * 2 && effective > min_cap):
 *       effective = max(effective / 2, min_cap)   // anti-LMK survival fallback
 *   max_slot_bytes = effective / 2 (for 2-slot O_DIRECT ping-pong)
 */
void qi_compute_ram_policy(uint64_t mem_total_bytes,
                           uint64_t mem_avail_bytes,
                           uint64_t min_cap_bytes,
                           uint64_t max_cap_bytes,
                           qi_ram_policy_t *out);

/* Convenience: reads live /proc/meminfo and computes adaptive 1/8 policy. */
int qi_get_live_ram_policy(uint64_t min_cap_bytes,
                           uint64_t max_cap_bytes,
                           qi_ram_policy_t *out);

#ifdef __cplusplus
}
#endif

#endif /* QI_TDB_H */
