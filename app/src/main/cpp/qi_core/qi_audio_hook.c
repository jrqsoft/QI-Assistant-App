/*
 * QI — Queiroz Intelligence
 * qi_audio_hook.c — Zero-Copy Text-to-Audio Dispatch implementation.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "qi_audio_hook.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static qi_audio_cb_t g_audio_cb   = NULL;
static void         *g_audio_ctx  = NULL;
static int           g_audio_fd   = -1;
static int           g_env_checked = 0;

static int qi_write_all(int fd, const void *buf, size_t len) {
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

void qi_audio_register_cb(qi_audio_cb_t cb, void *user_ctx) {
    g_audio_cb  = cb;
    g_audio_ctx = user_ctx;
}

int qi_audio_open_fifo(const char *path) {
    qi_audio_close_fifo();
    if (!path || !path[0]) return -EINVAL;
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return -errno;
    g_audio_fd = fd;
    g_env_checked = 1;
    return 0;
}

void qi_audio_close_fifo(void) {
    if (g_audio_fd >= 0) {
        close(g_audio_fd);
        g_audio_fd = -1;
    }
}

static void qi_audio_lazy_init_env(void) {
    if (g_env_checked) return;
    g_env_checked = 1;
    const char *env_path = getenv("QI_AUDIO_FIFO");
    if (env_path && env_path[0]) {
        (void)qi_audio_open_fifo(env_path);
    }
}

int qi_audio_emit(const char *text_ptr,
                  size_t text_len,
                  uint64_t seq_op64,
                  uint32_t chunk_id,
                  uint32_t flags) {
    if (!text_ptr || text_len == 0) return 0;

    qi_audio_lazy_init_env();

    /* 1. Direct zero-copy C11/NDK pointer callback */
    if (g_audio_cb) {
        qi_audio_span_t span;
        span.text_ptr = text_ptr;
        span.text_len = text_len;
        span.seq_op64 = seq_op64;
        span.chunk_id = chunk_id;
        span.flags    = flags;
        g_audio_cb(&span, g_audio_ctx);
    }

    /* 2. Optional 16-byte bare-metal binary wire sink (FIFO/pipe/file) */
    if (g_audio_fd >= 0) {
        qi_audio_wire_hdr_t hdr;
        memcpy(hdr.magic, QI_AUDIO_WIRE_MAGIC, 4);
        hdr.text_len = (uint32_t)text_len;
        hdr.seq_op64 = seq_op64;
        int rc = qi_write_all(g_audio_fd, &hdr, sizeof(hdr));
        if (rc != 0) return rc;
        rc = qi_write_all(g_audio_fd, text_ptr, text_len);
        if (rc != 0) return rc;
    }

    return 0;
}

int qi_audio_emit_sentences(const char *text_ptr,
                            size_t text_len,
                            uint64_t seq_op64,
                            uint32_t base_flags) {
    if (!text_ptr || text_len == 0) return 0;

    size_t start = 0;
    uint32_t chunk_id = 0;

    for (size_t i = 0; i < text_len; ++i) {
        char c = text_ptr[i];
        int is_end = (c == '.' || c == '!' || c == '?' || c == '\n');
        if (!is_end) continue;

        /* Trim leading whitespace without copying */
        while (start <= i && (uint8_t)text_ptr[start] <= 0x20u) start++;
        size_t slen = (i >= start) ? (i - start + 1u) : 0u;
        if (slen > 0) {
            uint32_t fl = base_flags | QI_AUDIO_FLAG_SENTENCE;
            if (i + 1u == text_len) fl |= QI_AUDIO_FLAG_FINAL;
            int rc = qi_audio_emit(text_ptr + start, slen, seq_op64, chunk_id++, fl);
            if (rc != 0) return rc;
        }
        start = i + 1u;
    }

    /* Emit any trailing fragment without terminal punctuation */
    while (start < text_len && (uint8_t)text_ptr[start] <= 0x20u) start++;
    if (start < text_len) {
        int rc = qi_audio_emit(text_ptr + start, text_len - start,
                               seq_op64, chunk_id,
                               base_flags | QI_AUDIO_FLAG_FINAL);
        if (rc != 0) return rc;
    }

    return 0;
}
