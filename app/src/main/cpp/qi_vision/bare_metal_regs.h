#pragma once

/*
 * QI-Base3-Vision (JRQ Soft)
 * bare_metal_regs.h — Bare-Metal ARM64/x86_64 Register & Inline Discipline
 *
 * Shared bare-metal DNA with QI-Base3-LLM:
 *  - Leaf hot-path kernels use BM_ALWAYS_INLINE so the compiler emits 0 BL calls
 *    and 0 stack-frame push/pop spills inside inner loops.
 *  - Restrict-qualified 64-byte aligned pointers eliminate alias reload stalls.
 *  - ARM64 AAPCS64 caller-saved scratch registers only: x0..x15 / v0..v7, v16..v31.
 */

#if defined(__GNUC__) || defined(__clang__)
#  define BM_ALWAYS_INLINE static inline __attribute__((always_inline))
#  define BM_HOT           __attribute__((hot))
#  define BM_NOINLINE      __attribute__((noinline))
#  define BM_RESTRICT      __restrict__
#  define BM_LIKELY(x)     __builtin_expect(!!(x), 1)
#  define BM_UNLIKELY(x)   __builtin_expect(!!(x), 0)
#  define BM_ALIGN64       __attribute__((aligned(64)))
#  define BM_PREFETCH_R(p) __builtin_prefetch((const void *)(p), 0, 3)
#  define BM_PREFETCH_W(p) __builtin_prefetch((const void *)(p), 1, 3)
#else
#  define BM_ALWAYS_INLINE static inline
#  define BM_HOT
#  define BM_NOINLINE
#  define BM_RESTRICT
#  define BM_LIKELY(x)     (x)
#  define BM_UNLIKELY(x)   (x)
#  define BM_ALIGN64
#  define BM_PREFETCH_R(p) ((void)0)
#  define BM_PREFETCH_W(p) ((void)0)
#endif
