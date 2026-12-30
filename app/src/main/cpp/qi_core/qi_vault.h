/*
 * QI — Queiroz Intelligence (v0.3)
 * qi_vault.h — Transactional Flash Vault:
 *   1. Quarantine Staging Cache (`staging.tdbl` + `staging.state`):
 *      stage (aprender), undo (voltar/desaprender), redo (avancar),
 *      discard (limpar rascunho), commit (promover validado ao banco principal).
 *      The committed main vault is NEVER contaminated until explicit `commit`.
 *   2. Contiguous < 4 GiB Rollover Segments (`YYYYMMDDHHMMSS[_NN].tdbl`):
 *      Appends sequentially into one active segment until near the 4 GiB limit
 *      (default 0xFC000000 = 3.9375 GiB -> native uint32_t offset for 32-bit
 *      ESP32 & FAT32 microSD compatibility, zero disk fragmentation).
 *   3. 16-Byte O(1) Hash Index (`qi_master.idx`):
 *      4 entries per 64-byte cache line -> (op_lo, op_hi, segment_id, verdict,
 *      flags, offset32), addressing up to 65,535 x 4 GiB = 256 TiB in O(1)
 *      with sub-2-microsecond exact lookups even at 50,000+ lessons.
 */

#ifndef QI_VAULT_H
#define QI_VAULT_H

#include "qi_prompt.h"
#include "qi_tdb.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_VAULT_IDX_MAGIC        "QIIDX03"
#define QI_VAULT_MAN_MAGIC        "QIMAN03"
#define QI_VAULT_VERSION          3u
#define QI_VAULT_MAX_SEGMENTS     65534u
#define QI_VAULT_EMPTY_SEG        0xFFFFu

/* Safe < 4 GiB ceiling (3.9375 GiB) -> 100% FAT32 & 32-bit ESP32 uint32_t native */
#define QI_VAULT_DEFAULT_ROLLOVER UINT32_C(0xFC000000)

/* 16-byte cache-line-packed O(1) hash slot (4 entries per 64 B cache line!) */
typedef struct {
    uint32_t op_lo;       /* low 32 bits of seq_op64 (32-bit ESP32 native) */
    uint32_t op_hi;       /* high 32 bits of seq_op64 */
    uint16_t segment_id;  /* 0..65534, or QI_VAULT_EMPTY_SEG (0xFFFF) = empty */
    uint8_t  verdict;     /* qi_verdict_t */
    uint8_t  flags;       /* bit 0 = valid/live */
    uint32_t offset32;    /* native 32-bit byte offset inside < 4 GiB segment */
} qi_idx_entry_t;

_Static_assert(sizeof(qi_idx_entry_t) == 16, "qi_idx_entry_t must be 16 bytes (4 per 64B cache line)");

typedef struct {
    char     magic[8];        /* "QIIDX03\0" */
    uint32_t version;         /* 3 */
    uint32_t capacity;        /* Power-of-2 hash table slot count */
    uint32_t count;           /* Active populated entries */
    uint32_t _pad;
    uint64_t checksum64;      /* FNV-1a over hash slots */
    uint64_t reserved[4];
} qi_idx_hdr_t;

_Static_assert(sizeof(qi_idx_hdr_t) == 64, "qi_idx_hdr_t must be 64 bytes");

typedef struct {
    uint16_t segment_id;
    uint8_t  sealed;          /* 1 = rolled over / read-only, 0 = active append segment */
    uint8_t  _pad;
    uint32_t byte_size;       /* Current size (< 4 GiB) */
    uint32_t record_count;
    uint32_t _pad2;
    uint64_t timestamp_id;    /* Numeric YYYYMMDDHHMMSS (unique, OS-sortable) */
    char     filename[40];    /* e.g. "20261229123200.tdbl" */
} qi_seg_info_t;

_Static_assert(sizeof(qi_seg_info_t) == 64, "qi_seg_info_t must be 64 bytes");

typedef struct {
    uint32_t segment_count;
    uint32_t committed_records;
    uint32_t hash_capacity;
    uint32_t rollover_limit_bytes;
    uint32_t staging_total;      /* Total records in staging.tdbl */
    uint32_t staging_cursor;     /* Active staging records (can undo down to 0, redo up to total) */
    uint32_t active_seg_bytes;   /* Bytes used in current active segment */
    char     active_seg_name[40];
} qi_vault_status_t;

typedef struct qi_vault qi_vault_t;

/*
 * Opens or creates a transactional QI Vault directory.
 * rollover_bytes == 0 uses QI_VAULT_DEFAULT_ROLLOVER (3.9375 GiB, < 4 GiB FAT32/ESP32 limit).
 */
int  qi_vault_open(const char *vault_dir,
                   const qi_l1_table_t *prompt_tbl,
                   uint32_t rollover_bytes,
                   qi_vault_t **out_vault);
void qi_vault_close(qi_vault_t *v);

/* Quarantine Staging Cache operations (NEVER touch main segments until commit!) */
int qi_vault_stage(qi_vault_t *v,
                   qi_verdict_t verdict,
                   int16_t confidence,
                   const char *prompt,
                   const char *response,
                   const char *correction,
                   uint32_t *out_stage_pos);

/* Time-travel inside staging cache: undo (voltar/desaprender) & redo (avancar). */
int qi_vault_undo(qi_vault_t *v, uint32_t *out_new_cursor);
int qi_vault_redo(qi_vault_t *v, uint32_t *out_new_cursor);

/* Wipe staging cache completely without touching committed main vault. */
int qi_vault_discard(qi_vault_t *v);

/*
 * Human-approved COMMIT: streams active staging records [0..cursor) sequentially
 * into the active < 4 GiB segment (auto-rolling over to a new numeric timestamp
 * segment if needed), updates the 16-byte O(1) hash index, and resets staging.
 */
int qi_vault_commit(qi_vault_t *v, uint32_t *out_committed);

/*
 * O(1) exact lookup by seq_op64:
 *   - If include_staging is true, checks active staging [0..cursor) first.
 *   - Then probes the 16-byte O(1) hash index (`qi_master.idx`) and reads
 *     directly at uint32_t `offset32` inside `segment_id`.
 * Returns 1 on validated CERTA hit, 0 on miss (or ERRADA override), < 0 on error.
 */
int qi_vault_lookup_exact(qi_vault_t *v,
                          const qi_prompt_sig_t *sig,
                          bool include_staging,
                          qi_learn_hit_t *out_hit);

void qi_vault_get_status(const qi_vault_t *v, qi_vault_status_t *out);

#ifdef __cplusplus
}
#endif

#endif /* QI_VAULT_H */
