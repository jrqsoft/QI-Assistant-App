#!/usr/bin/env python3
"""
QI-Base3-Vision (JRQ Soft) — TILE16-256b Streaming Repacker (Termux / Linux / Android)

Reorganiza arquivos `.tdb3v` (FLUX.2 / Z-Image DiT) e `.tdb3t` (Qwen3 Text Encoder)
do layout clássico Row-Major para o layout `TILE16-256b` (alinhado em 256 bits / 64 B):
  - B3-9 : 640 B por tile (10 linhas de cache, 20 x 256 bits) — mesmo tamanho exato!
  - B3-27: 896 B por tile (14 linhas de cache, 28 x 256 bits) — mesmo tamanho exato!

Segurança:
  - 100% streaming (< 4 MiB de RAM) — roda liso no Termux sem numpy nem pip!
  - NUNCA altera nem apaga o arquivo original: cria `<arquivo>.tile16` ao lado.
  - Verifica tamanho final byte-a-byte e liga a flag `TILE16_256B` no cabeçalho.

Uso no Termux:
  python3 repack_tile16_256b.py /caminho/para/flux2_klein_4b.tdb3v
  python3 repack_tile16_256b.py /caminho/para/qwen3_4b.tdb3t
"""

import os
import struct
import sys
import time

PAGE_ALIGN = 4096
B3_BLOCK_SIZE = 64

TDB3V_MAGIC = b"QITDB3V\x00"
TDB3V_FLAG_TILE16_256B = 1 << 3
TDB3V_HDR_FMT = "<8s13I5fI4x4Q"
TDB3V_FLAGS_OFF = 80

TDB3T_MAGIC = b"QITDB3T\x00"
TDB3T_FLAG_TILE16_256B = 1 << 1
TDB3T_HDR_FMT = "<8s24I2fI4x4Q"
TDB3T_FLAGS_OFF = 112


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def b3_block_bytes(fmt: int) -> int:
    return 40 if fmt == 1 else 56


def b3_mat_bytes(rows: int, cols: int, fmt: int) -> int:
    return rows * (cols // B3_BLOCK_SIZE) * b3_block_bytes(fmt)


def build_tile16_byte_map(fmt: int):
    """Precomputes (src_byte_in_block, dst_byte_in_tile) for each row r in 0..15."""
    tables = []
    if fmt == 1:  # B3-9 (40 B -> 640 B)
        for r in range(16):
            pairs = []
            for k in range(8):
                pairs.append((0 + k,  128 + k * 32 + r))       # pos1 byte k
                pairs.append((8 + k,  128 + k * 32 + 16 + r))  # neg1 byte k
                pairs.append((16 + k, 384 + k * 32 + r))       # pos3 byte k
                pairs.append((24 + k, 384 + k * 32 + 16 + r))  # neg3 byte k
            for c in range(4):
                pairs.append((32 + c, 0  + r * 4 + c))         # scale_lo[r]
                pairs.append((36 + c, 64 + r * 4 + c))         # scale_hi[r]
            tables.append(pairs)
    else:  # B3-27 (56 B -> 896 B)
        for r in range(16):
            pairs = []
            for k in range(8):
                pairs.append((0 + k,  128 + k * 32 + r))       # pos1 byte k
                pairs.append((8 + k,  128 + k * 32 + 16 + r))  # neg1 byte k
                pairs.append((16 + k, 384 + k * 32 + r))       # pos3 byte k
                pairs.append((24 + k, 384 + k * 32 + 16 + r))  # neg3 byte k
                pairs.append((32 + k, 640 + k * 32 + r))       # pos9 byte k
                pairs.append((40 + k, 640 + k * 32 + 16 + r))  # neg9 byte k
            for c in range(4):
                pairs.append((48 + c, 0  + r * 4 + c))         # scale_lo[r]
                pairs.append((52 + c, 64 + r * 4 + c))         # scale_hi[r]
            tables.append(pairs)
    return tables


def copy_range(fin, fout, length: int, chunk: int = 4 * 1024 * 1024):
    rem = length
    while rem > 0:
        buf = fin.read(min(chunk, rem))
        if not buf:
            raise EOFError("Unexpected EOF while copying passthrough bytes")
        fout.write(buf)
        rem -= len(buf)


def collect_tdb3v_matrices(hdr_bytes: bytes):
    fields = struct.unpack_from(TDB3V_HDR_FMT, hdr_bytes, 0)
    (magic, version, arch, b3_fmt, D, M, n_heads, HD,
     n_double, n_single, TD, lat_ch, patch_sz, _steps,
     _rth, _eps, _vs, _vsh, _fs, flags,
     data_offset, total_bytes, _vo, _vb) = fields
    if magic != TDB3V_MAGIC or version != 2:
        raise ValueError(f"Unsupported .tdb3v header (version={version})")
    if flags & TDB3V_FLAG_TILE16_256B:
        return None, flags, b3_fmt, total_bytes

    PD = lat_ch * patch_sz * patch_sz
    off = data_offset

    # Global FP32 heads
    for cnt in (D * PD, D, D * 256, D, D * D, D, PD * D, PD):
        off = align_up(off, 64) + cnt * 4
    # Page-aligned FP16/FP32 global modulations
    off = align_up(off, PAGE_ALIGN)
    off = align_up(off, 64) + D * TD * 2
    off = align_up(off, 64) + D * 4
    for cnt in (6 * D * D, 6 * D * D, 3 * D * D, 2 * D * D):
        off = align_up(off, 64) + cnt * 2

    mats = []

    def push_b3(rows, cols):
        nonlocal off
        off = align_up(off, 64)
        sz = b3_mat_bytes(rows, cols, b3_fmt)
        mats.append((off, rows, cols, sz))
        off += sz

    for _ in range(n_double):
        off = align_up(off, PAGE_ALIGN)
        for _ in range(4):
            off = align_up(off, 64) + HD * 4
        for _ in range(2):  # img + txt streams
            push_b3(3 * D, D)
            push_b3(D, D)
            push_b3(M, D)
            push_b3(M, D)
            push_b3(D, M)

    for _ in range(n_single):
        off = align_up(off, PAGE_ALIGN)
        for _ in range(2):
            off = align_up(off, 64) + HD * 4
        push_b3(3 * D, D)
        push_b3(D, D)
        push_b3(M, D)
        push_b3(M, D)
        push_b3(D, M)

    return mats, flags, b3_fmt, total_bytes


def collect_tdb3t_matrices(hdr_bytes: bytes):
    fields = struct.unpack_from(TDB3T_HDR_FMT, hdr_bytes, 0)
    magic = fields[0]
    version = fields[1]
    b3_fmt = fields[2]
    vocab_size = fields[3]
    D = fields[4]
    M = fields[5]
    n_layers = fields[6]
    n_heads = fields[7]
    n_kv_heads = fields[8]
    HD = fields[9]
    flags = fields[27]
    data_offset = fields[30]
    total_bytes = fields[31]

    if magic != TDB3T_MAGIC or version != 1:
        raise ValueError(f"Unsupported .tdb3t header (version={version})")
    if flags & TDB3T_FLAG_TILE16_256B:
        return None, flags, b3_fmt, total_bytes

    QD = n_heads * HD
    KVD = n_kv_heads * HD
    off = align_up(data_offset, PAGE_ALIGN)
    off += vocab_size * D * 2  # FP16 embed_tokens

    mats = []

    def push_b3(rows, cols):
        nonlocal off
        off = align_up(off, 64)
        sz = b3_mat_bytes(rows, cols, b3_fmt)
        mats.append((off, rows, cols, sz))
        off += sz

    for _ in range(n_layers):
        off = align_up(off, PAGE_ALIGN)
        for cnt in (D, D, HD, HD):
            off = align_up(off, 64) + cnt * 4
        push_b3(QD, D)
        push_b3(KVD, D)
        push_b3(KVD, D)
        push_b3(D, QD)
        push_b3(M, D)
        push_b3(M, D)
        push_b3(D, M)

    return mats, flags, b3_fmt, total_bytes


def repack_file(in_path: str, out_path: str):
    file_size = os.path.getsize(in_path)
    with open(in_path, "rb") as fin:
        hdr_page = bytearray(fin.read(PAGE_ALIGN))

    magic = bytes(hdr_page[:8])
    if magic == TDB3V_MAGIC:
        kind = ".tdb3v (FLUX.2 / DiT)"
        mats, flags, b3_fmt, _ = collect_tdb3v_matrices(hdr_page)
        flags_off = TDB3V_FLAGS_OFF
        new_flags = flags | TDB3V_FLAG_TILE16_256B
    elif magic == TDB3T_MAGIC:
        kind = ".tdb3t (Qwen3 Encoder)"
        mats, flags, b3_fmt, _ = collect_tdb3t_matrices(hdr_page)
        flags_off = TDB3T_FLAGS_OFF
        new_flags = flags | TDB3T_FLAG_TILE16_256B
    else:
        raise ValueError(f"Arquivo desconhecido (magic={magic!r}). Esperado QITDB3V ou QITDB3T.")

    if mats is None:
        print(f"[OK] {in_path} já está alinhado em TILE16-256b! Nada a fazer.")
        return

    blk_sz = b3_block_bytes(b3_fmt)
    tile_sz = 16 * blk_sz
    fmt_name = "B3-9 (640B/tile)" if b3_fmt == 1 else "B3-27 (896B/tile)"
    byte_map = build_tile16_byte_map(b3_fmt)

    print(f"=== QI-Base3-Vision TILE16-256b Streaming Repacker ===")
    print(f"  Tipo      : {kind} · {fmt_name}")
    print(f"  Entrada   : {in_path} ({file_size / (1024 * 1024):.1f} MiB)")
    print(f"  Saída     : {out_path} (original 100% preservado!)")
    print(f"  Matrizes  : {len(mats)}")

    struct.pack_into("<I", hdr_page, flags_off, new_flags)
    t0 = time.monotonic()
    total_b3 = sum(m[3] for m in mats)
    done_b3 = 0

    with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
        fout.write(hdr_page)
        fin.seek(PAGE_ALIGN)
        cursor = PAGE_ALIGN

        for idx, (m_off, rows, cols, m_sz) in enumerate(mats):
            if m_off > cursor:
                copy_range(fin, fout, m_off - cursor)
                cursor = m_off
            elif m_off < cursor:
                raise RuntimeError(f"Overlap detected at matrix {idx}: {m_off} < {cursor}")

            if rows % 16 != 0:
                copy_range(fin, fout, m_sz)
                cursor += m_sz
                done_b3 += m_sz
                continue

            n_blocks = cols // B3_BLOCK_SIZE
            row_bytes = n_blocks * blk_sz
            strip_bytes = 16 * row_bytes
            dst = bytearray(strip_bytes)
            dst_mv = memoryview(dst)

            n_strips = rows // 16
            for _ in range(n_strips):
                raw = fin.read(strip_bytes)
                if len(raw) != strip_bytes:
                    raise EOFError("Unexpected EOF inside Base-3 matrix strip")
                raw_mv = memoryview(raw)
                for r in range(16):
                    row_mv = raw_mv[r * row_bytes : (r + 1) * row_bytes]
                    for src_b, dst_b in byte_map[r]:
                        dst_mv[dst_b::tile_sz] = row_mv[src_b::blk_sz]
                fout.write(dst)

            cursor += m_sz
            done_b3 += m_sz
            if (idx + 1) % 8 == 0 or (idx + 1) == len(mats):
                dt = max(time.monotonic() - t0, 1e-6)
                pct = (done_b3 * 100.0) / max(total_b3, 1)
                mb_s = (cursor / (1024 * 1024)) / dt
                print(f"  [{pct:5.1f}%] Matriz {idx + 1:3d}/{len(mats)} · {mb_s:5.1f} MiB/s", flush=True)

        if cursor < file_size:
            copy_range(fin, fout, file_size - cursor)
            cursor = file_size

    out_size = os.path.getsize(out_path)
    if out_size != file_size:
        raise RuntimeError(f"Size mismatch: in={file_size}, out={out_size}")

    dt = max(time.monotonic() - t0, 1e-6)
    print(f"\n[PRONTO!] {out_size / (1024 * 1024):.1f} MiB gravados em {dt:.1f}s ({(out_size / (1024 * 1024)) / dt:.1f} MiB/s)")
    print(f"  Original intacto : {in_path}")
    print(f"  Novo TILE16-256b : {out_path}")
    print(f"  Para ativar (guardando backup do original):")
    print(f"    mv \"{in_path}\" \"{in_path}.bak\" && mv \"{out_path}\" \"{in_path}\"")


def main():
    if len(sys.argv) < 2:
        print("Uso: python3 repack_tile16_256b.py <arquivo.tdb3v|arquivo.tdb3t> [saida]")
        sys.exit(1)
    in_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) >= 3 else (in_path + ".tile16")
    if os.path.abspath(in_path) == os.path.abspath(out_path):
        print("ERRO: saída não pode ser igual à entrada (preservamos o original!).")
        sys.exit(2)
    repack_file(in_path, out_path)


if __name__ == "__main__":
    main()
