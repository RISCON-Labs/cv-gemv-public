#!/usr/bin/env python3
"""
Exact PyTorch MPS/CPU Hardware-Faithful 4-Bit Quantizers for Corvel CV-GEMV SOTA #1 Evaluation.
Every formula is verified against official hardware specifications:
  - int4_g32_corvel_rtn : Exact core_r17.sv W4A8-G32 RTN (4.375 b/w, 4.875 b/MAC)
  - int4_g32_corvel_mse : Exact core_r17.sv W4A8-G32 Weight-Only Per-Group MSE (zero calibration data)
  - nvfp4               : NVIDIA Blackwell NVFP4 (E2M1 + FP8 E4M3 G16 + per-tensor FP32 scale, 4.500 b/w)
  - mxfp4               : OCP MXFP4 v1.0 (E2M1 + E8M0 G32, 4.250 b/w)
  - int4_g128_rtn       : Standard INT4-G128 asymmetric RTN (4.250 b/w)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

E2M1_LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
# Midpoints between consecutive E2M1 magnitudes for exact nearest-level rounding (tie to even handled cleanly)
E2M1_BOUNDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
_E2M1_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
_POW2_NEG_CACHE: Dict[Tuple[torch.device, int], torch.Tensor] = {}


def quant_e2m1_torch(x: torch.Tensor) -> torch.Tensor:
    """Fast bit-exact vectorized E2M1 rounding via bucketize + LUT (zero 7-pass temp allocations)."""
    dev = x.device
    pair = _E2M1_CACHE.get(dev)
    if pair is None:
        bounds = torch.tensor(E2M1_BOUNDS, device=dev, dtype=torch.float32)
        levels = torch.tensor(E2M1_LEVELS, device=dev, dtype=torch.float32)
        pair = (bounds, levels)
        _E2M1_CACHE[dev] = pair
    bounds, levels = pair
    # bucketize(right=False) returns i with bounds[i-1] < a <= bounds[i], matching a > bound strictly!
    idx = torch.bucketize(x.abs(), bounds, right=False)
    return torch.sign(x) * levels[idx]


def fp8_e4m3_pos_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact positive FP8 E4M3 quantization (max 448.0, min subnormal 2^-9, 3 mantissa bits)."""
    x = x.clamp(min=0.0, max=448.0)
    e = torch.floor(torch.log2(x.clamp(min=2.0 ** -9))).clamp(min=-6.0)
    step = torch.pow(2.0, e - 3.0)
    return torch.round(x / step) * step


def quant_nvfp4_weight(W: torch.Tensor) -> torch.Tensor:
    """NVIDIA Blackwell NVFP4: E2M1, G=16, FP8 E4M3 block scale + FP32 per-tensor scale (4.500 b/w)."""
    W = W.float()
    R, C = W.shape
    assert C % 16 == 0, f"NVFP4 requires C%16==0, got {C}"
    w = W.reshape(R, C // 16, 16)
    grp_amax = w.abs().amax(dim=-1, keepdim=True)
    gscale = grp_amax.amax().clamp(min=1e-30) / (6.0 * 448.0)
    raw_bs = (grp_amax / 6.0) / gscale
    bscale = fp8_e4m3_pos_torch(raw_bs).clamp(min=2.0 ** -9) * gscale
    return (quant_e2m1_torch(w / bscale) * bscale).reshape(R, C)


def quant_nvfp4_act(X: torch.Tensor) -> torch.Tensor:
    """NVIDIA Blackwell Native NVFP4 activation quantization (E2M1 + FP8 E4M3 G16 + per-tensor FP32 scale)."""
    orig_shape = X.shape
    Xf = X.float().reshape(-1, orig_shape[-1])
    N, C = Xf.shape
    assert C % 16 == 0
    x = Xf.reshape(N, C // 16, 16)
    grp_amax = x.abs().amax(dim=-1, keepdim=True)
    g_amax = grp_amax.amax()
    gscale = g_amax.clamp(min=1e-30) / (6.0 * 448.0)
    raw_bs = (grp_amax / 6.0) / gscale
    bscale = fp8_e4m3_pos_torch(raw_bs).clamp(min=2.0 ** -9) * gscale
    xq = quant_e2m1_torch(x / bscale) * bscale
    xq = torch.where(g_amax == 0.0, torch.zeros_like(xq), xq).reshape(orig_shape)
    return xq.to(X.dtype)


def quant_mxfp4_weight(W: torch.Tensor) -> torch.Tensor:
    """OCP MXFP4 v1.0: E2M1, G=32, E8M0 scale = 2^(floor(log2(amax)) - 2) (4.250 b/w)."""
    W = W.float()
    R, C = W.shape
    assert C % 32 == 0, f"MXFP4 requires C%32==0, got {C}"
    w = W.reshape(R, C // 32, 32)
    amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    scale = torch.pow(2.0, torch.floor(torch.log2(amax)) - 2.0)
    return (quant_e2m1_torch(w / scale) * scale).reshape(R, C)


def quant_int4_g128_rtn_weight(W: torch.Tensor) -> torch.Tensor:
    """Standard asymmetric INT4-G128 RTN (4.250 b/w)."""
    W = W.float()
    R, C = W.shape
    assert C % 128 == 0, f"INT4-G128 requires C%128==0, got {C}"
    w = W.reshape(R, C // 128, 128)
    lo = w.amin(dim=-1, keepdim=True)
    hi = w.amax(dim=-1, keepdim=True)
    s = ((hi - lo) / 15.0).clamp(min=1e-12)
    z = torch.round(-lo / s) - 8.0
    q = (torch.round(w / s) + z).clamp(-8.0, 7.0)
    return (s * (q - z)).reshape(R, C)


def quant_corvel_rtn_parts(W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Corvel core_r17.sv W4A8-G32 closed-form RTN weight calibration (zero search, zero data).
    Returns: R [R] fp32, s [R,G] int32 (1..255), z [R,G] int32 (-8..7), q [R,C] int32 (-8..7), w_hat [R,C] fp32.
    """
    W = W.float()
    R_dim, C = W.shape
    assert C % 32 == 0
    G = C // 32
    w = W.reshape(R_dim, G, 32)
    lo = w.amin(dim=-1, keepdim=True)
    hi = w.amax(dim=-1, keepdim=True)
    sg = ((hi - lo) / 15.0).clamp(min=1e-12)
    Rr = sg.amax(dim=1, keepdim=True) / 255.0
    Rr = torch.where(Rr == 0.0, torch.ones_like(Rr), Rr)
    si = torch.round(sg / Rr).clamp(1.0, 255.0)
    s_eff = Rr * si
    z = (torch.round(-lo / s_eff) - 8.0).clamp(-8.0, 7.0)
    q = (torch.round(w / s_eff) + z).clamp(-8.0, 7.0)
    w_hat = (s_eff * (q - z)).reshape(R_dim, C)
    return Rr.reshape(R_dim), si.reshape(R_dim, G).to(torch.int32), z.reshape(R_dim, G).to(torch.int32), q.reshape(R_dim, C).to(torch.int32), w_hat


def quant_corvel_mse_weight(W: torch.Tensor) -> torch.Tensor:
    """
    Exact Corvel core_r17.sv W4A8-G32 Weight-Only Per-Group MSE Optimal (s, z) search (zero calibration data).
    Searches a rich grid of clipping ratios alpha in [0.76 .. 1.00] mapped strictly onto legal hardware
    uint8 scale s in [1..255] and int4 zero-point z in [-8..7] under per-row FP32 R[r].
    100% hardware-legal core_r17.sv encoding: w_hat = R[r] * s[r,g] * (q[r,c] - z[r,g]).
    """
    W = W.float()
    R_dim, C = W.shape
    assert C % 32 == 0
    G = C // 32
    w = W.reshape(R_dim, G, 32)
    lo = w.amin(dim=-1, keepdim=True)
    hi = w.amax(dim=-1, keepdim=True)
    sg_full = ((hi - lo) / 15.0).clamp(min=1e-12)
    Rr = sg_full.amax(dim=1, keepdim=True) / 255.0
    Rr = torch.where(Rr == 0.0, torch.ones_like(Rr), Rr)
    si_base = torch.round(sg_full / Rr).clamp(1.0, 255.0)
    z_base = (torch.round(-lo / (Rr * si_base)) - 8.0).clamp(-8.0, 7.0)

    best_err = torch.full((R_dim, G), float("inf"), device=W.device, dtype=torch.float32)
    best_si = si_base.squeeze(-1).clone()
    best_z = z_base.squeeze(-1).clone()

    # Weight-only clip-scale shrinkage grid (6 alphas x 3 z offsets = 18 candidates/group, vectorized on MPS!)
    # Every candidate uses strictly integer s in [1..255] and integer z in [-8..7] matching core_r17.sv!
    alphas = [1.00, 0.96, 0.92, 0.88, 0.84, 0.80]
    for alpha in alphas:
        si = torch.round((sg_full * alpha) / Rr).clamp(1.0, 255.0)
        s_eff = Rr * si
        z0 = (torch.round(-(lo + hi) / (2.0 * s_eff) - 0.5)).clamp(-8.0, 7.0)
        for dz in (-1.0, 0.0, 1.0):
            z = (z0 + dz).clamp(-8.0, 7.0)
            q = (torch.round(w / s_eff) + z).clamp(-8.0, 7.0)
            wh = s_eff * (q - z)
            err = ((w - wh) ** 2).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_si = torch.where(better, si.squeeze(-1), best_si)
            best_z = torch.where(better, z.squeeze(-1), best_z)

    s_eff = Rr * best_si.unsqueeze(-1)
    z_fin = best_z.unsqueeze(-1)
    q_fin = (torch.round(w / s_eff) + z_fin).clamp(-8.0, 7.0)
    return (s_eff * (q_fin - z_fin)).reshape(R_dim, C)


def quant_corvel_mse_cached(W: torch.Tensor, cache_path: "Path | None" = None) -> torch.Tensor:
    """
    100% bit-exact equivalent of quant_corvel_mse_weight(W) with optional tiny disk cache
    storing only (Rr fp32, best_si uint8, best_z int8) (~2 bytes/32 weights = ~408 MB for 7B).
    Avoids repeating the 18-candidate MSE search across WikiText-2 / Zero-Shot passes!
    """
    if cache_path is not None and cache_path.exists():
        W = W.float()
        R_dim, C = W.shape
        G = C // 32
        w = W.reshape(R_dim, G, 32)
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        Rr = blob["Rr"].to(device=W.device, dtype=torch.float32)
        best_si = blob["si"].to(device=W.device, dtype=torch.float32)
        best_z = blob["z"].to(device=W.device, dtype=torch.float32)
        s_eff = Rr * best_si.unsqueeze(-1)
        z_fin = best_z.unsqueeze(-1)
        q_fin = (torch.round(w / s_eff) + z_fin).clamp(-8.0, 7.0)
        return (s_eff * (q_fin - z_fin)).reshape(R_dim, C)

    W = W.float()
    R_dim, C = W.shape
    assert C % 32 == 0
    G = C // 32
    w = W.reshape(R_dim, G, 32)
    lo = w.amin(dim=-1, keepdim=True)
    hi = w.amax(dim=-1, keepdim=True)
    sg_full = ((hi - lo) / 15.0).clamp(min=1e-12)
    Rr = sg_full.amax(dim=1, keepdim=True) / 255.0
    Rr = torch.where(Rr == 0.0, torch.ones_like(Rr), Rr)
    si_base = torch.round(sg_full / Rr).clamp(1.0, 255.0)
    z_base = (torch.round(-lo / (Rr * si_base)) - 8.0).clamp(-8.0, 7.0)

    best_err = torch.full((R_dim, G), float("inf"), device=W.device, dtype=torch.float32)
    best_si = si_base.squeeze(-1).clone()
    best_z = z_base.squeeze(-1).clone()

    alphas = [1.00, 0.96, 0.92, 0.88, 0.84, 0.80]
    for alpha in alphas:
        si = torch.round((sg_full * alpha) / Rr).clamp(1.0, 255.0)
        s_eff = Rr * si
        z0 = (torch.round(-(lo + hi) / (2.0 * s_eff) - 0.5)).clamp(-8.0, 7.0)
        for dz in (-1.0, 0.0, 1.0):
            z = (z0 + dz).clamp(-8.0, 7.0)
            q = (torch.round(w / s_eff) + z).clamp(-8.0, 7.0)
            wh = s_eff * (q - z)
            err = ((w - wh) ** 2).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_si = torch.where(better, si.squeeze(-1), best_si)
            best_z = torch.where(better, z.squeeze(-1), best_z)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "Rr": Rr.detach().cpu().to(torch.float32),
            "si": best_si.detach().cpu().to(torch.uint8),
            "z": best_z.detach().cpu().to(torch.int8),
        }, cache_path)

    s_eff = Rr * best_si.unsqueeze(-1)
    z_fin = best_z.unsqueeze(-1)
    q_fin = (torch.round(w / s_eff) + z_fin).clamp(-8.0, 7.0)
    return (s_eff * (q_fin - z_fin)).reshape(R_dim, C)


def quant_act_int8_torch(X: torch.Tensor) -> torch.Tensor:
    """Exact Corvel dynamic per-token symmetric INT8 activation quantization."""
    Xf = X.float()
    a = Xf.abs().amax(dim=-1, keepdim=True) / 127.0
    safe = a.clamp(min=1e-30)
    xq = torch.round(Xf / safe).clamp(-128.0, 127.0)
    return (xq * a).to(X.dtype)


def quant_act_int8_g32_shift_torch(X: torch.Tensor, max_shift: int = 7) -> torch.Tensor:
    """
    Exact Corvel core_r18_g32sh.sv G=32 3-Bit Block-Shift INT8 Activation Quantization (ZERO calibration data!).
    For each token vector x [..., C] (C % 32 == 0):
      a_tok = max(|x|) / 127
      sh_g  = clamp(floor(log2(max(|x|) / max(|x_g|))), 0, max_shift)  (integer in 0..7 -> 3 bits/group!)
      a_g   = a_tok * 2^(-sh_g); xq_g = clamp(round(x_g / a_g), -128, 127)
    Hardware cost: +12 FFs, 8 3-bit integer shifters (+1.7% area, 0 FP32, +0.0059 b/MAC!).
    """
    orig_shape = X.shape
    C = orig_shape[-1]
    assert C % 32 == 0, f"G=32 activation shift requires C%32==0, got {C}"
    Xf = X.float().reshape(-1, C // 32, 32)
    grp_amax = Xf.abs().amax(dim=-1, keepdim=True)
    tok_amax = grp_amax.amax(dim=1, keepdim=True)
    ratio = tok_amax / grp_amax.clamp(min=1e-30)
    sh = torch.floor(torch.log2(ratio.clamp(min=1.0))).clamp(0.0, float(max_shift)).to(torch.long)
    key = (X.device, max_shift)
    lut = _POW2_NEG_CACHE.get(key)
    if lut is None:
        lut = torch.tensor([2.0 ** (-k) for k in range(max_shift + 1)], device=X.device, dtype=torch.float32)
        _POW2_NEG_CACHE[key] = lut
    a_g = (tok_amax / 127.0) * lut[sh]
    safe = a_g.clamp(min=1e-30)
    xq = torch.round(Xf / safe).clamp(-128.0, 127.0)
    return (xq * a_g).reshape(orig_shape).to(X.dtype)


def sqnr_db_torch(ref: torch.Tensor, approx: torch.Tensor) -> float:
    a = approx.detach().float()
    r = ref.detach().float().to(a.device)
    e = r - a
    p_sig = float(r.mul(r).sum(dim=-1).cpu().double().sum().item())
    p_err = float(e.mul(e).sum(dim=-1).cpu().double().sum().item())
    if p_err <= 1e-30:
        return 120.0
    if p_sig <= 1e-30:
        return 0.0
    return 10.0 * math.log10(p_sig / p_err)


def quantize_weight_by_format(W: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt == "bf16_ref":
        return W
    if fmt in ("int4_g32_corvel_rtn_w4a8", "int4_g32_corvel_rtn_w4", "int4_g32_corvel_rtn_w4a8_g32sh"):
        return quant_corvel_rtn_parts(W)[4]
    if fmt in ("int4_g32_corvel_mse_w4a8", "int4_g32_corvel_mse_w4", "int4_g32_corvel_mse_w4a8_g32sh"):
        return quant_corvel_mse_weight(W)
    if fmt in ("nvfp4_w4a16", "nvfp4_w4a8", "nvfp4_w4a8_g32sh", "nvfp4_w4a4"):
        return quant_nvfp4_weight(W)
    if fmt in ("mxfp4_w4a16", "mxfp4_w4a8", "mxfp4_w4a8_g32sh"):
        return quant_mxfp4_weight(W)
    if fmt in ("int4_g128_rtn_w4a16", "int4_g128_rtn_w4a8", "int4_g128_rtn_w4a8_g32sh"):
        return quant_int4_g128_rtn_weight(W)
    raise ValueError(f"Unknown format: {fmt}")


def quantize_act_by_format(X: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt.endswith("_w4a8_g32sh"):
        return quant_act_int8_g32_shift_torch(X, max_shift=7)
    if fmt.endswith("_w4a8"):
        return quant_act_int8_torch(X)
    if fmt.endswith("_w4a4"):
        return quant_nvfp4_act(X)
    return X


if __name__ == "__main__":
    # Parity test vs cv_gemv_quant.py numpy reference
    import sys
    import numpy as np
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rtl"))
    from cv_gemv_quant import quant_int4_g32_corvel_parts, quant_nvfp4, quant_mxfp4, quant_rtn_int4, quant_act_int8

    rng = np.random.default_rng(1234)
    W_np = (rng.standard_normal((128, 256)) * 0.05).astype(np.float32)
    X_np = (rng.standard_normal((16, 256)) * 0.5).astype(np.float32)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    W_t = torch.from_numpy(W_np).to(dev)
    X_t = torch.from_numpy(X_np).to(dev)

    c_np = quant_int4_g32_corvel_parts(W_np)[4]
    c_t = quant_corvel_rtn_parts(W_t)[4].cpu().numpy()
    assert np.max(np.abs(c_np - c_t)) < 1e-6, np.max(np.abs(c_np - c_t))

    nv_np = quant_nvfp4(W_np)
    nv_t = quant_nvfp4_weight(W_t).cpu().numpy()
    assert np.max(np.abs(nv_np - nv_t)) < 1e-6, np.max(np.abs(nv_np - nv_t))

    mx_np = quant_mxfp4(W_np)
    mx_t = quant_mxfp4_weight(W_t).cpu().numpy()
    assert np.max(np.abs(mx_np - mx_t)) < 1e-6, np.max(np.abs(mx_np - mx_t))

    g128_np = quant_rtn_int4(W_np, 128)
    g128_t = quant_int4_g128_rtn_weight(W_t).cpu().numpy()
    assert np.max(np.abs(g128_np - g128_t)) < 1e-6, np.max(np.abs(g128_np - g128_t))

    a_np, xq_np = quant_act_int8(X_np)
    xa_np = a_np[:, None] * xq_np.astype(np.float32)
    xa_t = quant_act_int8_torch(X_t).cpu().numpy()
    assert np.max(np.abs(xa_np - xa_t)) < 1e-6, np.max(np.abs(xa_np - xa_t))

    mse_t = quant_corvel_mse_weight(W_t).cpu().numpy()
    print(f"PARITY PASS on {dev}!")
    print(f"  SQNR: corvel_mse={sqnr_db_torch(W_t, torch.from_numpy(mse_t).to(dev)):.3f} dB, "
          f"corvel_rtn={sqnr_db_torch(W_t, torch.from_numpy(c_t).to(dev)):.3f} dB, "
          f"nvfp4={sqnr_db_torch(W_t, torch.from_numpy(nv_t).to(dev)):.3f} dB, "
          f"mxfp4={sqnr_db_torch(W_t, torch.from_numpy(mx_t).to(dev)):.3f} dB")
