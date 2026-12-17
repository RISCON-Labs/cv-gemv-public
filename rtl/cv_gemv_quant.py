#!/usr/bin/env python3
"""
Corvel CV-GEMV W4A8-G32 Pure-Python/NumPy Reference Engine, SOTA 4-Bit Quantizer Benchmark,
and Zero-Dependency HuggingFace Safetensors Loader (BF16 / F16 / F32 -> float32).
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def fnv64_i32(vals: List[int]) -> str:
    h = 0xCBF29CE484222325
    prime = 0x100000001B3
    mask = 0xFFFFFFFFFFFFFFFF
    for v in vals:
        u = int(v) & 0xFFFFFFFF
        for b in range(4):
            h = ((h ^ ((u >> (b * 8)) & 0xFF)) * prime) & mask
    return f"{h:016x}"


def sat32(v: int) -> int:
    if v > INT32_MAX:
        return INT32_MAX
    if v < INT32_MIN:
        return INT32_MIN
    return int(v)


def cv_gemv_ref_py(
    rows: int,
    groups: int,
    skip_zero: int,
    q: np.ndarray,          # [rows, groups*32], int8 in [-8, 7]
    s: np.ndarray,          # [rows, groups], uint8 in [0, 255]
    z: np.ndarray,          # [rows, groups], int8 in [-8, 7]
    x: np.ndarray,          # [groups*32], int8 in [-128, 127]
    group_zero: np.ndarray, # [groups], uint8 0/1
) -> List[int]:
    """Exact pure-Python arbitrary-precision integer reference matching SPEC.md & core_r16.sv."""
    cols = groups * 32
    assert q.shape == (rows, cols)
    assert s.shape == (rows, groups) and z.shape == (rows, groups)
    assert x.shape == (cols,) and group_zero.shape == (groups,)
    out: List[int] = []
    xl = [int(v) for v in x]
    gzl = [int(v) for v in group_zero]
    for r in range(rows):
        acc = 0
        qr = q[r]
        sr = s[r]
        zr = z[r]
        for g in range(groups):
            if skip_zero and gzl[g]:
                continue
            zv = int(zr[g])
            sv = int(sr[g])
            base = g * 32
            gsum = 0
            for k in range(32):
                gsum += (int(qr[base + k]) - zv) * xl[base + k]
            acc += sv * gsum
        out.append(sat32(acc))
    return out


def write_fixture_txt(
    path: Path,
    rows: int,
    groups: int,
    skip_zero: int,
    q: np.ndarray,
    s: np.ndarray,
    z: np.ndarray,
    x: np.ndarray,
    group_zero: np.ndarray,
) -> None:
    lines = [f"{rows} {groups} {int(bool(skip_zero))}"]
    lines.append(" ".join(str(int(v)) for v in group_zero))
    lines.append(" ".join(str(int(v)) for v in x))
    for r in range(rows):
        lines.append(" ".join(str(int(v)) for v in s[r]))
        lines.append(" ".join(str(int(v)) for v in z[r]))
        lines.append(" ".join(str(int(v)) for v in q[r]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Pure-NumPy Exact 4-Bit Quantizers (matching Corvel studies/compare/formats.py)
# ---------------------------------------------------------------------------
def quant_int4_g32_corvel_parts(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact CV-GEMV W4A8-G32 calibration:
      R[r] (fp32), s[r,g] (uint8 1..255), z[r,g] (int8 -8..7), q[r,c] (int8 -8..7), w_hat (fp32).
    """
    W = np.asarray(W, dtype=np.float32)
    R, C = W.shape
    assert C % 32 == 0
    G = C // 32
    w = W.reshape(R, G, 32)
    lo = w.min(axis=-1, keepdims=True)
    hi = w.max(axis=-1, keepdims=True)
    sg = np.maximum((hi - lo) / np.float32(15.0), np.float32(1e-12))
    Rr = sg.max(axis=1, keepdims=True) / np.float32(255.0)
    Rr = np.where(Rr == 0.0, np.float32(1.0), Rr)
    si = np.clip(np.rint(sg / Rr), 1.0, 255.0).astype(np.uint8)
    s_eff = Rr * si.astype(np.float32)
    z = np.clip(np.rint(-lo / s_eff) - 8.0, -8.0, 7.0).astype(np.int8)
    q = np.clip(np.rint(w / s_eff) + z.astype(np.float32), -8.0, 7.0).astype(np.int8)
    w_hat = (s_eff * (q.astype(np.float32) - z.astype(np.float32))).reshape(R, C)
    return (
        Rr.reshape(R),
        si.reshape(R, G),
        z.reshape(R, G),
        q.reshape(R, C),
        w_hat,
    )


def quant_rtn_int4(W: np.ndarray, group_size: int) -> np.ndarray:
    W = np.asarray(W, dtype=np.float32)
    R, C = W.shape
    rem = C % group_size
    if rem != 0:
        pad = group_size - rem
        Wp = np.pad(W, ((0, 0), (0, pad)), mode="constant", constant_values=np.float32(0.0))
    else:
        Wp = W
    Cp = Wp.shape[1]
    w = Wp.reshape(R, Cp // group_size, group_size)
    lo = w.min(axis=-1, keepdims=True)
    hi = w.max(axis=-1, keepdims=True)
    s = np.maximum((hi - lo) / np.float32(15.0), np.float32(1e-12))
    z = np.rint(-lo / s) - np.float32(8.0)
    q = np.clip(np.rint(w / s) + z, -8.0, 7.0)
    return (s * (q - z)).reshape(R, Cp)[:, :C]


def _e2m1(x: np.ndarray) -> np.ndarray:
    a = np.minimum(np.abs(x), np.float32(6.0))
    idx = np.argmin(np.abs(a[..., None] - E2M1), axis=-1)
    return np.sign(x).astype(np.float32) * E2M1[idx]


def quant_mxfp4(W: np.ndarray) -> np.ndarray:
    """OCP MXFP4: E2M1 elements, 32-element blocks, E8M0 scale 2^(floor(log2(amax))-2)."""
    W = np.asarray(W, dtype=np.float32)
    R, C = W.shape
    assert C % 32 == 0
    w = W.reshape(R, C // 32, 32)
    amax = np.maximum(np.abs(w).max(axis=-1, keepdims=True), np.float32(1e-30))
    scale = np.power(np.float32(2.0), np.floor(np.log2(amax)) - np.float32(2.0)).astype(np.float32)
    return (_e2m1(w / scale) * scale).reshape(R, C)


def quant_mxfp4_ceil(W: np.ndarray) -> np.ndarray:
    """OCP MXFP4 no-clip variant: E8M0 scale 2^ceil(log2(amax / 6))."""
    W = np.asarray(W, dtype=np.float32)
    R, C = W.shape
    assert C % 32 == 0
    w = W.reshape(R, C // 32, 32)
    amax = np.maximum(np.abs(w).max(axis=-1, keepdims=True), np.float32(1e-30))
    scale = np.power(np.float32(2.0), np.ceil(np.log2(amax / np.float32(6.0)))).astype(np.float32)
    return (_e2m1(w / scale) * scale).reshape(R, C)


def _fp8_e4m3(x: np.ndarray) -> np.ndarray:
    x = np.minimum(x, np.float32(448.0))
    e = np.maximum(np.floor(np.log2(np.maximum(x, np.float32(2.0 ** -9)))), np.float32(-6.0))
    step = np.power(np.float32(2.0), e - np.float32(3.0))
    return (np.rint(x / step) * step).astype(np.float32)


def quant_nvfp4(W: np.ndarray) -> np.ndarray:
    """NVIDIA NVFP4: E2M1 elements, 16-element blocks, FP8 E4M3 block scale under per-tensor FP32 scale."""
    W = np.asarray(W, dtype=np.float32)
    R, C = W.shape
    assert C % 16 == 0
    w = W.reshape(R, C // 16, 16)
    gscale = np.float32(max(float(np.abs(W).max()), 1e-30) / (6.0 * 448.0))
    raw_bs = (np.abs(w).max(axis=-1, keepdims=True) / np.float32(6.0)) / gscale
    bscale = np.maximum(_fp8_e4m3(raw_bs), np.float32(2.0 ** -9)) * gscale
    return (_e2m1(w / bscale) * bscale).reshape(R, C)


def quant_act_int8(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Dynamic per-token symmetric INT8 activations (matching CV-GEMV SPEC.md)."""
    X = np.asarray(X, dtype=np.float32)
    a = np.abs(X).max(axis=-1) / np.float32(127.0)
    safe = np.where(a == 0.0, np.float32(1.0), a)
    xq = np.clip(np.rint(X / safe[:, None]), -128.0, 127.0).astype(np.int8)
    xq[a == 0.0] = 0
    return a, xq


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref64 = np.asarray(ref, dtype=np.float64)
    err64 = ref64 - np.asarray(approx, dtype=np.float64)
    p_sig = float(np.sum(ref64 * ref64))
    p_err = float(np.sum(err64 * err64))
    if p_err <= 1e-30:
        return 120.0
    if p_sig <= 1e-30:
        return 0.0
    return 10.0 * math.log10(p_sig / p_err)


# ---------------------------------------------------------------------------
# Pure-Python/NumPy Safetensors Loader (BF16 / F16 / F32 -> float32)
# ---------------------------------------------------------------------------
def load_safetensors_header(path: Path) -> Tuple[int, Dict[str, Any]]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def read_safetensor_f32(path: Path, data_offset: int, meta: Dict[str, Any]) -> np.ndarray:
    dtype = meta["dtype"]
    shape = tuple(meta["shape"])
    s0, s1 = meta["data_offsets"]
    with path.open("rb") as f:
        f.seek(data_offset + s0)
        raw = f.read(s1 - s0)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        return u32.view("<f4").reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")
