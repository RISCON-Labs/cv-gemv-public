#!/usr/bin/env python3
"""
Corvel CV-GEMV R18 — Cloud-2a IN-SAMPLE Full LLM Evaluation Runner (Qwen2.5-3B & Qwen2.5-7B ONLY).

HARD SCOPE GUARD:
  - ONLY evaluates in-sample models: Qwen2.5-3B and Qwen2.5-7B.
  - STRICTLY FORBIDS unseen/holdout models (Qwen2.5-14B, Mistral-7B-v0.3, etc.) and unseen corpora
    (C4 validation, MMLU, GSM8K), which are reserved for post-lock non-Gemini blind adjudication.
  - STRICTLY FORBIDS Llama / Gemma / llama.cpp (evaluation scope policy).

Evaluates 12 formats (6 shared weight families) in a single weight-shared streaming pass:
  1. bf16_ref
  2. int4_g32_corvel_mse_w4           (4.375 b/w, W4A16 weight-only)
  3. int4_g32_corvel_mse_w4a8_g32sh   (4.375 b/w, 4.881 b/MAC, core_r18_g32sh MSE, zero-calibration)
  4. int4_g32_corvel_rtn_w4a8_g32sh   (4.375 b/w, 4.881 b/MAC, core_r18_g32sh zero-search RTN)
  5. int4_g32_corvel_mse_w4a8         (4.375 b/w, 4.875 b/MAC, core_r18/r17 legacy per-token INT8 MSE)
  6. int4_g32_corvel_rtn_w4a8         (4.375 b/w, 4.875 b/MAC, core_r18/r17 legacy per-token INT8 RTN)
  7. nvfp4_w4a16                      (4.500 b/w, Blackwell E2M1 + E4M3 G16, BF16 act)
  8. nvfp4_w4a8_g32sh                 (4.500 b/w, fair same-activation comparator: NVFP4 W + G=32 3-bit shift INT8 A)
  9. nvfp4_w4a8                       (4.500 b/w, NVFP4 W + per-token INT8 A)
 10. nvfp4_w4a4                       (4.500 b/w, Blackwell native NVFP4 W4A4)
 11. mxfp4_w4a16                      (4.250 b/w, OCP MXFP4 v1.0 E2M1 + E8M0 G32, BF16 act)
 12. int4_g128_rtn_w4a16              (4.250 b/w, standard asymmetric INT4-G128 RTN, BF16 act)

Outputs per-window WikiText-2 NLL (146/146 windows = 299,008 tokens), all-layer SQNR,
per-item Zero-Shot correctness (5x500 = 2,500 items), 10,000-resample paired bootstrap 95% CIs
(Delta-PPL, Delta-NLL, Delta-Acc), and exact two-sided McNemar p-values.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from quant_ops import (
    quant_corvel_mse_cached,
    quantize_act_by_format,
    quantize_weight_by_format,
    sqnr_db_torch,
)
from stream_qwen2 import (
    SafetensorIndex,
    _run_layer_with_prequant_weights,
    build_rope_cache,
    peak_rss_gb,
    rms_norm,
    weight_family_of,
)

torch.set_num_threads(4)

ALLOWED_IN_SAMPLE_MODELS = ("Qwen2.5-3B", "Qwen2.5-7B")
HF_REPO_MAP = {
    "Qwen2.5-3B": "Qwen/Qwen2.5-3B",
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B",
}

CLOUD2A_FORMATS = [
    "bf16_ref",
    "int4_g32_corvel_mse_w4",
    "int4_g32_corvel_mse_w4a8_g32sh",
    "int4_g32_corvel_rtn_w4a8_g32sh",
    "int4_g32_corvel_mse_w4a8",
    "int4_g32_corvel_rtn_w4a8",
    "nvfp4_w4a16",
    "nvfp4_w4a8_g32sh",
    "nvfp4_w4a8",
    "nvfp4_w4a4",
    "mxfp4_w4a16",
    "int4_g128_rtn_w4a16",
]

PRIMARY_CANDIDATES = [
    "int4_g32_corvel_mse_w4a8_g32sh",
    "int4_g32_corvel_rtn_w4a8_g32sh",
    "int4_g32_corvel_mse_w4",
]

COMPARATORS = [
    "bf16_ref",
    "int4_g32_corvel_mse_w4a8",
    "int4_g32_corvel_rtn_w4a8",
    "nvfp4_w4a16",
    "nvfp4_w4a8_g32sh",
    "nvfp4_w4a8",
    "nvfp4_w4a4",
    "mxfp4_w4a16",
    "int4_g128_rtn_w4a16",
]

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261203


def _empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def exact_mcnemar_two_sided_p(n_a_only: int, n_b_only: int) -> float:
    """Exact two-sided McNemar p-value via binomial(n=b+c, p=0.5) using log-gamma (overflow-safe)."""
    n = n_a_only + n_b_only
    if n == 0:
        return 1.0
    k = min(n_a_only, n_b_only)
    log_half_n = -n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    tail = 0.0
    for i in range(0, k + 1):
        lp = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(lp)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ppl(
    nll_a: List[float],
    tok_a: List[int],
    nll_b: List[float],
    tok_b: List[int],
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """10,000-resample paired bootstrap over 146 WikiText-2 windows for Delta-PPL & Delta-NLL (A - B)."""
    na = np.asarray(nll_a, dtype=np.float64)
    nb = np.asarray(nll_b, dtype=np.float64)
    ta = np.asarray(tok_a, dtype=np.float64)
    tb = np.asarray(tok_b, dtype=np.float64)
    assert na.shape == nb.shape == ta.shape == tb.shape
    w = na.shape[0]
    mean_a = float(na.sum() / ta.sum())
    mean_b = float(nb.sum() / tb.sum())
    ppl_a = math.exp(mean_a)
    ppl_b = math.exp(mean_b)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, w, size=(n_boot, w))
    ba = na[idx].sum(axis=1) / ta[idx].sum(axis=1)
    bb = nb[idx].sum(axis=1) / tb[idx].sum(axis=1)
    dnll = ba - bb
    dppl = np.exp(ba) - np.exp(bb)

    nll_lo, nll_hi = np.percentile(dnll, [2.5, 97.5])
    ppl_lo, ppl_hi = np.percentile(dppl, [2.5, 97.5])
    frac_lt = float(np.mean(dnll < 0.0))
    frac_gt = float(np.mean(dnll > 0.0))
    p_two = min(1.0, 2.0 * min(frac_lt, frac_gt))

    return {
        "n_windows": w,
        "n_boot": n_boot,
        "ppl_a": round(ppl_a, 5),
        "ppl_b": round(ppl_b, 5),
        "delta_ppl_a_minus_b": round(ppl_a - ppl_b, 5),
        "delta_ppl_ci95": [round(float(ppl_lo), 5), round(float(ppl_hi), 5)],
        "delta_nll_a_minus_b": round(mean_a - mean_b, 6),
        "delta_nll_ci95": [round(float(nll_lo), 6), round(float(nll_hi), 6)],
        "pct_boot_a_lower_ppl": round(100.0 * frac_lt, 2),
        "bootstrap_p_two_sided": round(p_two, 6),
    }


def paired_bootstrap_zeroshot(
    corr_a_by_task: Dict[str, List[int]],
    corr_b_by_task: Dict[str, List[int]],
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Exact two-sided McNemar + 10,000-resample paired bootstrap for pooled & per-task Zero-Shot."""
    tasks = list(corr_a_by_task.keys())
    per_task_stats: Dict[str, Any] = {}
    all_a: List[int] = []
    all_b: List[int] = []
    rng = np.random.default_rng(seed)

    # Stratified per-task resamples also yield macro-5-task bootstrap distribution
    task_boot_diffs = []
    for t in tasks:
        va = np.asarray(corr_a_by_task[t], dtype=np.int32)
        vb = np.asarray(corr_b_by_task[t], dtype=np.int32)
        n = va.shape[0]
        all_a.extend(va.tolist())
        all_b.extend(vb.tolist())
        n_a_only = int(np.sum((va == 1) & (vb == 0)))
        n_b_only = int(np.sum((va == 0) & (vb == 1)))
        p_mc = exact_mcnemar_two_sided_p(n_a_only, n_b_only)
        idx = rng.integers(0, n, size=(n_boot, n))
        d_pp = 100.0 * (va[idx].mean(axis=1) - vb[idx].mean(axis=1))
        task_boot_diffs.append(d_pp)
        lo, hi = np.percentile(d_pp, [2.5, 97.5])
        per_task_stats[t] = {
            "n": n,
            "acc_a_pct": round(100.0 * float(va.mean()), 2),
            "acc_b_pct": round(100.0 * float(vb.mean()), 2),
            "delta_pp_a_minus_b": round(100.0 * float(va.mean() - vb.mean()), 2),
            "delta_pp_ci95": [round(float(lo), 2), round(float(hi), 2)],
            "discordant_a_only": n_a_only,
            "discordant_b_only": n_b_only,
            "mcnemar_exact_p": round(p_mc, 6),
        }

    va_all = np.asarray(all_a, dtype=np.int32)
    vb_all = np.asarray(all_b, dtype=np.int32)
    n_tot = va_all.shape[0]
    n_a_only_tot = int(np.sum((va_all == 1) & (vb_all == 0)))
    n_b_only_tot = int(np.sum((va_all == 0) & (vb_all == 1)))
    p_mc_tot = exact_mcnemar_two_sided_p(n_a_only_tot, n_b_only_tot)
    macro_boot = np.mean(np.stack(task_boot_diffs, axis=0), axis=0)
    m_lo, m_hi = np.percentile(macro_boot, [2.5, 97.5])
    macro_a = statistics.mean([per_task_stats[t]["acc_a_pct"] for t in tasks])
    macro_b = statistics.mean([per_task_stats[t]["acc_b_pct"] for t in tasks])

    return {
        "n_items_total": n_tot,
        "n_boot": n_boot,
        "macro_acc_a_pct": round(macro_a, 2),
        "macro_acc_b_pct": round(macro_b, 2),
        "delta_macro_pp_a_minus_b": round(macro_a - macro_b, 2),
        "delta_macro_pp_ci95": [round(float(m_lo), 2), round(float(m_hi), 2)],
        "pooled_discordant_a_only": n_a_only_tot,
        "pooled_discordant_b_only": n_b_only_tot,
        "pooled_mcnemar_exact_p": round(p_mc_tot, 6),
        "per_task": per_task_stats,
    }


def quant_weight_cached(w_raw: torch.Tensor, fam: str, mse_cache_dir: Optional[Path], lidx: int, pn: str) -> torch.Tensor:
    if fam in ("int4_g32_corvel_mse_w4a8", "int4_g32_corvel_mse_w4", "int4_g32_corvel_mse_w4a8_g32sh"):
        cp = (mse_cache_dir / f"L{lidx:02d}_{pn.replace('.', '_')}.pt") if mse_cache_dir else None
        return quant_corvel_mse_cached(w_raw, cp)
    return quantize_weight_by_format(w_raw, fam)


def load_wikitext2_windows_safe(model_dir: Path, wt2_parquet: Optional[Path], ds_cache: Path, seqlen: int = 2048) -> Tuple[torch.Tensor, Dict[str, Any]]:
    if wt2_parquet and wt2_parquet.exists():
        table = pq.read_table(wt2_parquet)
        text = "\n\n".join(table.column("text").to_pylist())
        src = str(wt2_parquet.name)
    else:
        os.environ["HF_DATASETS_CACHE"] = str(ds_cache)
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])
        src = "Salesforce/wikitext:wikitext-2-raw-v1:test"
    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    n_avail = len(ids) // seqlen
    windows = torch.tensor(ids[: n_avail * seqlen], dtype=torch.long).reshape(n_avail, seqlen)
    return windows, {
        "source": src,
        "total_tokens_test": len(ids),
        "seqlen": seqlen,
        "windows_available": n_avail,
        "windows_evaluated": n_avail,
        "tokens_evaluated": n_avail * seqlen,
        "full_test_split": True,
    }


def load_zeroshot_tasks_safe(cache_dir: Path, n_per_task: int = 500) -> Dict[str, List[Dict[str, Any]]]:
    """Exact same 5x500 Zero-Shot loader as sota1/run_benchmark_suite.py (in-sample benchmarks ONLY)."""
    os.environ["HF_DATASETS_CACHE"] = str(cache_dir)
    tasks: Dict[str, List[Dict[str, Any]]] = {}

    def take(ds):
        n = len(ds) if (n_per_task <= 0 or n_per_task >= len(ds)) else n_per_task
        return [ds[i] for i in range(n)]

    for cfg_name, key, use_norm in [("ARC-Easy", "arc_easy", False), ("ARC-Challenge", "arc_challenge", True)]:
        ds = load_dataset("allenai/ai2_arc", cfg_name, split="test")
        items = []
        for ex in take(ds):
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            if ex["answerKey"] not in labels:
                continue
            gold = labels.index(ex["answerKey"])
            ctx = f"Question: {ex['question']}\nAnswer:"
            items.append({"choices": [(ctx, " " + t) for t in texts], "gold": gold, "norm": use_norm})
        tasks[key] = items

    ds_piqa = load_dataset("baber/piqa", split="validation")
    items = []
    for ex in take(ds_piqa):
        ctx = f"Question: {ex['goal']}\nAnswer:"
        items.append({"choices": [(ctx, " " + ex["sol1"]), (ctx, " " + ex["sol2"])],
                      "gold": int(ex["label"]), "norm": True})
    tasks["piqa"] = items

    ds_hs = load_dataset("Rowan/hellaswag", split="validation")
    items = []
    for ex in take(ds_hs):
        if ex["label"] == "":
            continue
        ctx = ex["activity_label"] + ": " + ex["ctx_a"] + (" " + ex["ctx_b"].capitalize() if ex["ctx_b"] else "")
        items.append({"choices": [(ctx, " " + e) for e in ex["endings"]],
                      "gold": int(ex["label"]), "norm": True})
    tasks["hellaswag"] = items

    ds_wg = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    items = []
    for ex in take(ds_wg):
        sent = ex["sentence"]
        idx = sent.index("_")
        prefix = sent[:idx].rstrip()
        suffix = sent[idx + 1:]
        c1 = (prefix + (" " if prefix else "") + ex["option1"], suffix)
        c2 = (prefix + (" " if prefix else "") + ex["option2"], suffix)
        items.append({"choices": [c1, c2], "gold": int(ex["answer"]) - 1, "norm": False})
    tasks["winogrande"] = items

    return tasks


def stream_forward_cached(
    model_dir: Path,
    input_ids_cpu: torch.Tensor,
    formats: List[str],
    device: torch.device,
    mse_cache_dir: Path,
    micro_bs: int = 8,
    compute_dtype: torch.dtype = torch.bfloat16,
    collect_sqnr: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    cfg = json.loads((model_dir / "config.json").read_text())
    st = SafetensorIndex(model_dir)
    n_layers = cfg["num_hidden_layers"]
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    eps = float(cfg["rms_norm_eps"])

    use_gpu_res = (device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 40 * (1024 ** 3))
    emb_w = st.load_keys(["model.embed_tokens.weight"])["model.embed_tokens.weight"]
    with torch.inference_mode():
        H0 = F.embedding(input_ids_cpu, emb_w).to(device=device if use_gpu_res else "cpu", dtype=compute_dtype)
    del emb_w
    gc.collect()

    H_by_fmt: Dict[str, torch.Tensor] = {fmt: H0.clone() for fmt in formats}
    del H0
    cos, sin = build_rope_cache(input_ids_cpu.shape[1], head_dim, rope_theta, device, compute_dtype)

    fam_groups: Dict[str, List[str]] = {}
    for fmt in formats:
        fam_groups.setdefault(weight_family_of(fmt), []).append(fmt)
    ordered_fams = (["bf16_ref"] if "bf16_ref" in fam_groups else []) + [k for k in fam_groups if k != "bf16_ref"]

    sqnr_stats: Dict[str, List[Dict[str, Any]]] = {fmt: [] for fmt in formats if fmt != "bf16_ref"}
    proj_names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

    t_pass = time.time()
    for lidx in range(n_layers):
        prefix = f"model.layers.{lidx}."
        keys = [f"{prefix}input_layernorm.weight", f"{prefix}post_attention_layernorm.weight"]
        for pn in proj_names:
            keys.append(f"{prefix}{pn}.weight")
            if st.has(f"{prefix}{pn}.bias"):
                keys.append(f"{prefix}{pn}.bias")
        raw = st.load_keys(keys)
        lw = {k[len(prefix):]: v for k, v in raw.items()}
        del raw

        ln1_w = lw["input_layernorm.weight"].to(device=device, dtype=compute_dtype)
        ln2_w = lw["post_attention_layernorm.weight"].to(device=device, dtype=compute_dtype)
        Bq = {pn: (lw[f"{pn}.bias"].to(device=device, dtype=compute_dtype) if f"{pn}.bias" in lw else None)
              for pn in proj_names}

        ref_X: Optional[Dict[str, torch.Tensor]] = {} if collect_sqnr else None
        ref_Y: Optional[Dict[str, torch.Tensor]] = {} if collect_sqnr else None

        for fam in ordered_fams:
            Wq_f32: Dict[str, torch.Tensor] = {}
            Wq_dev: Dict[str, torch.Tensor] = {}
            w_sqnr_fam: Dict[str, float] = {}
            for pn in proj_names:
                w_raw = lw[f"{pn}.weight"].to(device=device, dtype=torch.float32)
                w_q = quant_weight_cached(w_raw, fam, mse_cache_dir, lidx, pn)
                if collect_sqnr and fam != "bf16_ref":
                    w_sqnr_fam[pn] = sqnr_db_torch(w_raw, w_q)
                    Wq_f32[pn] = w_q
                Wq_dev[pn] = w_q.to(compute_dtype)
                del w_raw, w_q

            for fmt in fam_groups[fam]:
                cap_x = ref_X if (collect_sqnr and fmt == "bf16_ref") else None
                H_by_fmt[fmt] = _run_layer_with_prequant_weights(
                    H_by_fmt[fmt], Wq_dev, Bq, ln1_w, ln2_w, cfg, fmt,
                    cos, sin, device, micro_bs, compute_dtype, None,
                    capture_ref_X=cap_x,
                )
                if collect_sqnr and fmt == "bf16_ref":
                    for pn in proj_names:
                        w_raw = lw[f"{pn}.weight"].to(device=device, dtype=torch.float32)
                        ref_Y[pn] = F.linear(ref_X[pn].to(device=device, dtype=torch.float32), w_raw).detach().cpu()
                        del w_raw
                elif collect_sqnr:
                    for pn in proj_names:
                        x_ref = ref_X[pn].to(device=device, dtype=torch.float32)
                        x_q = quantize_act_by_format(x_ref, fmt)
                        y_q = F.linear(x_q, Wq_f32[pn])
                        o_sqnr = sqnr_db_torch(ref_Y[pn], y_q)
                        sqnr_stats[fmt].append({
                            "layer": lidx, "proj": pn,
                            "weight_sqnr_db": round(w_sqnr_fam[pn], 4),
                            "output_sqnr_db": round(o_sqnr, 4),
                        })
                        del x_ref, x_q, y_q
            del Wq_dev, Wq_f32

        del lw, ln1_w, ln2_w, Bq, ref_X, ref_Y
        if device.type == "mps":
            _empty_cache(device)
        if (lidx + 1) % 7 == 0 or lidx + 1 == n_layers:
            print(f"    layer {lidx+1:2d}/{n_layers} ({time.time()-t_pass:.1f}s, rss={peak_rss_gb():.2f}GB)", flush=True)

    norm_w = st.load_keys(["model.norm.weight"])["model.norm.weight"].to(device=device, dtype=compute_dtype)
    with torch.inference_mode():
        for fmt in formats:
            H_buf = H_by_fmt[fmt]
            on_dev = (H_buf.device == device)
            for i in range(0, H_buf.shape[0], micro_bs):
                j = min(H_buf.shape[0], i + micro_bs)
                h = H_buf[i:j] if on_dev else H_buf[i:j].to(device=device, dtype=compute_dtype)
                rn = rms_norm(h, norm_w, eps)
                H_buf[i:j] = rn if on_dev else rn.detach().to("cpu", dtype=H_buf.dtype)
    del norm_w, cos, sin
    _empty_cache(device)
    gc.collect()
    return H_by_fmt, sqnr_stats


def score_nll_per_window(
    model_dir: Path,
    H_by_fmt: Dict[str, torch.Tensor],
    input_ids_cpu: torch.Tensor,
    device: torch.device,
    compute_dtype: torch.dtype = torch.bfloat16,
    win_chunk: int = 2,
) -> Dict[str, Tuple[List[float], List[int]]]:
    """Returns per-window (nll_sum_list, tok_count_list) for paired bootstrap."""
    st = SafetensorIndex(model_dir)
    lm_key = "lm_head.weight" if st.has("lm_head.weight") else "model.embed_tokens.weight"
    lm_w = st.load_keys([lm_key])[lm_key].to(device=device, dtype=compute_dtype)

    n_win, seqlen = input_ids_cpu.shape
    tok_per_win = seqlen - 1
    out: Dict[str, Tuple[List[float], List[int]]] = {}
    with torch.inference_mode():
        for fmt, H_cpu in H_by_fmt.items():
            win_nlls: List[float] = []
            win_toks: List[int] = []
            for i in range(0, n_win, win_chunk):
                j = min(n_win, i + win_chunk)
                h = H_cpu[i:j, :-1, :].to(device=device, dtype=compute_dtype)
                lbl = input_ids_cpu[i:j, 1:].to(device=device, dtype=torch.long)
                logits = F.linear(h, lm_w).float()  # [B, L-1, V]
                loss_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lbl.reshape(-1), reduction="none")
                loss_win = loss_tok.reshape(j - i, tok_per_win).sum(dim=1).cpu().tolist()
                win_nlls.extend([float(v) for v in loss_win])
                win_toks.extend([tok_per_win] * (j - i))
                del h, lbl, logits, loss_tok
            out[fmt] = (win_nlls, win_toks)
    del lm_w
    _empty_cache(device)
    gc.collect()
    return out


def eval_wikitext2_full_cloud2a(
    model_name: str,
    model_dir: Path,
    wt2_parquet: Optional[Path],
    ds_cache: Path,
    formats: List[str],
    device: torch.device,
    mse_cache_dir: Path,
    ckpt_path: Path,
    macro_batch: int,
    micro_bs: int,
) -> Dict[str, Any]:
    t0 = time.time()
    windows, meta = load_wikitext2_windows_safe(model_dir, wt2_parquet, ds_cache, seqlen=2048)
    n_win = windows.shape[0]
    assert meta["full_test_split"], f"Expected full_test_split=True, got {meta}"

    if ckpt_path.exists():
        ck = json.loads(ckpt_path.read_text())
        done_win = int(ck["windows_done"])
        per_win_nll = {f: list(ck["per_win_nll"][f]) for f in formats}
        per_win_tok = {f: list(ck["per_win_tok"][f]) for f in formats}
        sqnr_summary = ck.get("sqnr_summary")
        elapsed_prev = float(ck.get("elapsed_s", 0.0))
        print(f"[WT2 FULL RESUME] {model_name}: resuming at window {done_win}/{n_win}", flush=True)
    else:
        done_win = 0
        per_win_nll = {f: [] for f in formats}
        per_win_tok = {f: [] for f in formats}
        sqnr_summary = None
        elapsed_prev = 0.0
        print(f"[WT2 FULL] {model_name}: {n_win}/{n_win} windows x 2048 = {n_win*2048:,} tokens (macro={macro_batch}, micro={micro_bs})", flush=True)

    for start in range(done_win, n_win, macro_batch):
        end = min(n_win, start + macro_batch)
        tb = time.time()
        batch_ids = windows[start:end]
        need_sqnr = (sqnr_summary is None and start == 0)
        H_map, sqnr_all = stream_forward_cached(
            model_dir, batch_ids, formats, device, mse_cache_dir,
            micro_bs=micro_bs, compute_dtype=torch.bfloat16, collect_sqnr=need_sqnr,
        )
        nll_win_map = score_nll_per_window(model_dir, H_map, batch_ids, device, compute_dtype=torch.bfloat16, win_chunk=2)
        for f, (ns_list, nt_list) in nll_win_map.items():
            per_win_nll[f].extend(ns_list)
            per_win_tok[f].extend(nt_list)
        del H_map
        gc.collect()
        _empty_cache(device)

        if need_sqnr:
            sqnr_summary = {}
            for f, rows in sqnr_all.items():
                ws = [r["weight_sqnr_db"] for r in rows]
                os_ = [r["output_sqnr_db"] for r in rows]
                sqnr_summary[f] = {
                    "layers": len(rows),
                    "mean_weight_sqnr_db": round(statistics.mean(ws), 4),
                    "median_weight_sqnr_db": round(statistics.median(ws), 4),
                    "min_weight_sqnr_db": round(min(ws), 4),
                    "mean_output_sqnr_db": round(statistics.mean(os_), 4),
                    "median_output_sqnr_db": round(statistics.median(os_), 4),
                    "min_output_sqnr_db": round(min(os_), 4),
                }
            win_rates = {}
            for cf in PRIMARY_CANDIDATES:
                wr = {}
                c_rows = sqnr_all[cf]
                for opp in ("int4_g32_corvel_mse_w4a8", "nvfp4_w4a16", "nvfp4_w4a8_g32sh", "nvfp4_w4a8", "nvfp4_w4a4", "mxfp4_w4a16", "int4_g128_rtn_w4a16"):
                    o_rows = sqnr_all[opp]
                    w_wins = sum(1 for a, b in zip(c_rows, o_rows) if a["weight_sqnr_db"] > b["weight_sqnr_db"])
                    o_wins = sum(1 for a, b in zip(c_rows, o_rows) if a["output_sqnr_db"] > b["output_sqnr_db"])
                    n_l = len(c_rows)
                    wr[opp] = {
                        "weight_wins": f"{w_wins}/{n_l}", "weight_win_pct": round(100.0 * w_wins / n_l, 2),
                        "weight_delta_db": round(sqnr_summary[cf]["mean_weight_sqnr_db"] - sqnr_summary[opp]["mean_weight_sqnr_db"], 4),
                        "output_wins": f"{o_wins}/{n_l}", "output_win_pct": round(100.0 * o_wins / n_l, 2),
                        "output_delta_db": round(sqnr_summary[cf]["mean_output_sqnr_db"] - sqnr_summary[opp]["mean_output_sqnr_db"], 4),
                    }
                win_rates[cf] = wr
            sqnr_summary["win_rates"] = win_rates

        ckpt_path.write_text(json.dumps({
            "windows_done": end, "per_win_nll": per_win_nll, "per_win_tok": per_win_tok,
            "sqnr_summary": sqnr_summary, "elapsed_s": round(elapsed_prev + (time.time() - t0), 1),
        }) + "\n")

        p_ref = math.exp(sum(per_win_nll["bf16_ref"]) / sum(per_win_tok["bf16_ref"]))
        p_g32 = math.exp(sum(per_win_nll["int4_g32_corvel_mse_w4a8_g32sh"]) / sum(per_win_tok["int4_g32_corvel_mse_w4a8_g32sh"]))
        p_nv16 = math.exp(sum(per_win_nll["nvfp4_w4a16"]) / sum(per_win_tok["nvfp4_w4a16"]))
        p_nvsh = math.exp(sum(per_win_nll["nvfp4_w4a8_g32sh"]) / sum(per_win_tok["nvfp4_w4a8_g32sh"]))
        print(f"  WT2 {model_name} windows {start:3d}..{end:3d}/{n_win} ({time.time()-tb:.1f}s, rss={peak_rss_gb():.2f}GB) | "
              f"bf16={p_ref:.4f} corvel_g32sh={p_g32:.4f} nvfp4_w4a16={p_nv16:.4f} nvfp4_g32sh={p_nvsh:.4f}", flush=True)

    ref_ppl = math.exp(sum(per_win_nll["bf16_ref"]) / sum(per_win_tok["bf16_ref"]))
    ppl_table = {}
    for f in formats:
        tot_nll = sum(per_win_nll[f])
        tot_tok = sum(per_win_tok[f])
        mean_nll = tot_nll / tot_tok
        ppl = math.exp(mean_nll)
        ppl_table[f] = {
            "ppl": round(ppl, 5),
            "mean_nll": round(mean_nll, 6),
            "delta_ppl_vs_bf16": round(ppl - ref_ppl, 5),
            "delta_pct_vs_bf16": round(100.0 * (ppl - ref_ppl) / ref_ppl, 4),
            "tokens_scored": tot_tok,
        }

    # 10,000-resample paired bootstrap across 146 windows
    paired_stats: Dict[str, Any] = {}
    for cand in PRIMARY_CANDIDATES:
        paired_stats[cand] = {}
        for comp in COMPARATORS:
            if comp == cand:
                continue
            paired_stats[cand][comp] = paired_bootstrap_ppl(
                per_win_nll[cand], per_win_tok[cand],
                per_win_nll[comp], per_win_tok[comp],
            )

    return {
        "meta": meta,
        "elapsed_s": round(elapsed_prev + (time.time() - t0), 1),
        "peak_rss_gb": round(peak_rss_gb(), 3),
        "perplexity": ppl_table,
        "paired_bootstrap_10k": paired_stats,
        "per_window_nll": {f: [round(x, 6) for x in per_win_nll[f]] for f in formats},
        "per_window_tok": per_win_tok["bf16_ref"],
        "sqnr_summary": sqnr_summary,
    }


def eval_zeroshot_500_cloud2a(
    model_name: str,
    model_dir: Path,
    tasks: Dict[str, List[Dict[str, Any]]],
    formats: List[str],
    device: torch.device,
    mse_cache_dir: Path,
    ckpt_path: Path,
    max_tokens_per_chunk: int = 150000,
    micro_bs: int = 128,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = json.loads((model_dir / "config.json").read_text())
    st = SafetensorIndex(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    flat_recs: List[Dict[str, Any]] = []
    for tname, items in tasks.items():
        for iidx, item in enumerate(items):
            for cidx, (ctx, cont) in enumerate(item["choices"]):
                ctx_ids = tok(ctx, add_special_tokens=False)["input_ids"]
                full_ids = tok(ctx + cont, add_special_tokens=False)["input_ids"]
                start_pos = len(ctx_ids)
                if start_pos >= len(full_ids):
                    start_pos = max(1, len(full_ids) - 1)
                flat_recs.append({
                    "key": f"{tname}|{iidx}|{cidx}",
                    "ids": full_ids,
                    "start": start_pos,
                })
    flat_recs.sort(key=lambda r: len(r["ids"]))

    all_buckets: List[Tuple[List[Dict[str, Any]], int]] = []
    cur: List[Dict[str, Any]] = []
    cur_pad = 0
    for r in flat_recs:
        rp = ((len(r["ids"]) + 7) // 8) * 8
        if cur and (rp != cur_pad or len(cur) >= 256):
            all_buckets.append((cur, cur_pad))
            cur = []
        cur.append(r)
        cur_pad = rp
    if cur:
        all_buckets.append((cur, cur_pad))

    chunks: List[List[Tuple[List[Dict[str, Any]], int]]] = []
    c_list: List[Tuple[List[Dict[str, Any]], int]] = []
    c_toks = 0
    for b_recs, b_pad in all_buckets:
        bt = len(b_recs) * b_pad
        if c_list and c_toks + bt > max_tokens_per_chunk:
            chunks.append(c_list)
            c_list = []
            c_toks = 0
        c_list.append((b_recs, b_pad))
        c_toks += bt
    if c_list:
        chunks.append(c_list)

    print(f"[Zero-Shot 5x500] {model_name}: {len(flat_recs)} seqs -> {len(all_buckets)} tight buckets in {len(chunks)} chunks", flush=True)

    if ckpt_path.exists():
        ck = json.loads(ckpt_path.read_text())
        done_chunks = int(ck["chunks_done"])
        scores: Dict[str, Dict[str, float]] = ck["scores"]
        elapsed_prev = float(ck.get("elapsed_s", 0.0))
        print(f"  Resuming Zero-Shot at chunk {done_chunks}/{len(chunks)}", flush=True)
    else:
        done_chunks = 0
        scores = {f: {} for f in formats}
        elapsed_prev = 0.0

    n_layers = cfg["num_hidden_layers"]
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    eps = float(cfg["rms_norm_eps"])
    fam_groups: Dict[str, List[str]] = {}
    for fmt in formats:
        fam_groups.setdefault(weight_family_of(fmt), []).append(fmt)
    ordered_fams = (["bf16_ref"] if "bf16_ref" in fam_groups else []) + [k for k in fam_groups if k != "bf16_ref"]
    proj_names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

    for cidx in range(done_chunks, len(chunks)):
        tc = time.time()
        chunk_spec = chunks[cidx]
        buckets: List[Tuple[List[Dict[str, Any]], torch.Tensor, torch.Tensor]] = []
        for recs, pad_len in chunk_spec:
            B = len(recs)
            ids_t = torch.full((B, pad_len), pad_id, dtype=torch.long)
            mask_t = torch.zeros((B, pad_len), dtype=torch.bool)
            for i, rr in enumerate(recs):
                L = len(rr["ids"])
                ids_t[i, :L] = torch.tensor(rr["ids"], dtype=torch.long)
                mask_t[i, :L] = True
            buckets.append((recs, ids_t, mask_t))
        max_pad = max(ids.shape[1] for _, ids, _ in buckets)
        tot_pad = sum(ids.numel() for _, ids, _ in buckets)
        cos, sin = build_rope_cache(max_pad, head_dim, rope_theta, device, torch.bfloat16)

        use_gpu_res = (device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 40 * (1024 ** 3))
        emb_w = st.load_keys(["model.embed_tokens.weight"])["model.embed_tokens.weight"]
        H_by_fmt: Dict[str, List[torch.Tensor]] = {f: [] for f in formats}
        with torch.inference_mode():
            for _recs, ids_t, _mask in buckets:
                h0 = F.embedding(ids_t, emb_w).to(device=device if use_gpu_res else "cpu", dtype=torch.bfloat16)
                for f in formats:
                    H_by_fmt[f].append(h0.clone())
                del h0
        del emb_w
        gc.collect()

        for lidx in range(n_layers):
            prefix = f"model.layers.{lidx}."
            keys = [f"{prefix}input_layernorm.weight", f"{prefix}post_attention_layernorm.weight"]
            for pn in proj_names:
                keys.append(f"{prefix}{pn}.weight")
                if st.has(f"{prefix}{pn}.bias"):
                    keys.append(f"{prefix}{pn}.bias")
            raw = st.load_keys(keys)
            lw = {k[len(prefix):]: v for k, v in raw.items()}
            del raw

            ln1_w = lw["input_layernorm.weight"].to(device=device, dtype=torch.bfloat16)
            ln2_w = lw["post_attention_layernorm.weight"].to(device=device, dtype=torch.bfloat16)
            Bq = {pn: (lw[f"{pn}.bias"].to(device=device, dtype=torch.bfloat16) if f"{pn}.bias" in lw else None)
                  for pn in proj_names}

            for fam in ordered_fams:
                Wq_dev: Dict[str, torch.Tensor] = {}
                for pn in proj_names:
                    w_raw = lw[f"{pn}.weight"].to(device=device, dtype=torch.float32)
                    w_q = quant_weight_cached(w_raw, fam, mse_cache_dir, lidx, pn)
                    Wq_dev[pn] = w_q.to(torch.bfloat16)
                    del w_raw, w_q

                for fmt in fam_groups[fam]:
                    for bidx, (_recs, _ids_t, mask_t) in enumerate(buckets):
                        H_by_fmt[fmt][bidx] = _run_layer_with_prequant_weights(
                            H_by_fmt[fmt][bidx], Wq_dev, Bq, ln1_w, ln2_w, cfg, fmt,
                            cos, sin, device, micro_bs, torch.bfloat16, mask_t,
                            capture_ref_X=None,
                        )
                del Wq_dev
                if device.type == "mps":
                    _empty_cache(device)

            del lw, ln1_w, ln2_w, Bq
            if (lidx + 1) % 7 == 0 or lidx + 1 == n_layers:
                print(f"    chunk {cidx+1}/{len(chunks)} layer {lidx+1:2d}/{n_layers} ({time.time()-tc:.1f}s, rss={peak_rss_gb():.2f}GB)", flush=True)

        # Batched LM-head scoring across all continuation tokens in each bucket (20x faster on L40S!)
        norm_w = st.load_keys(["model.norm.weight"])["model.norm.weight"].to(device=device, dtype=torch.bfloat16)
        lm_key = "lm_head.weight" if st.has("lm_head.weight") else "model.embed_tokens.weight"
        lm_w = st.load_keys([lm_key])[lm_key].to(device=device, dtype=torch.bfloat16)
        with torch.inference_mode():
            for fmt in formats:
                for bidx, (recs, _ids_t, _mask_t) in enumerate(buckets):
                    H_cpu = H_by_fmt[fmt][bidx]
                    h_pieces = []
                    lbl_pieces = []
                    lengths = []
                    for idx, r in enumerate(recs):
                        L = len(r["ids"])
                        s = r["start"]
                        h_pieces.append(H_cpu[idx, s - 1 : L - 1, :])
                        lbl_pieces.append(torch.tensor(r["ids"][s:L], dtype=torch.long))
                        lengths.append(L - s)
                    H_cat = torch.cat(h_pieces, dim=0)
                    lbl_cat = torch.cat(lbl_pieces, dim=0)
                    tok_losses = []
                    for ti in range(0, H_cat.shape[0], 2048):
                        tj = min(H_cat.shape[0], ti + 2048)
                        hc = rms_norm(H_cat[ti:tj].to(device=device, dtype=torch.bfloat16), norm_w, eps)
                        logits = F.linear(hc, lm_w).float()
                        lc = lbl_cat[ti:tj].to(device=device)
                        tok_losses.append(F.cross_entropy(logits, lc, reduction="none").cpu())
                    all_loss = torch.cat(tok_losses, dim=0).numpy()
                    off = 0
                    for r, clen in zip(recs, lengths):
                        scores[fmt][r["key"]] = -float(all_loss[off : off + clen].sum())
                        off += clen
                H_by_fmt[fmt] = []
        del norm_w, lm_w, H_by_fmt, cos, sin, buckets
        _empty_cache(device)
        gc.collect()

        ckpt_path.write_text(json.dumps({
            "chunks_done": cidx + 1, "scores": scores,
            "elapsed_s": round(elapsed_prev + (time.time() - t0), 1),
        }) + "\n")
        print(f"  ZS {model_name} chunk {cidx+1}/{len(chunks)} done (padded={tot_pad:,}, {time.time()-tc:.1f}s, rss={peak_rss_gb():.2f}GB)", flush=True)

    results: Dict[str, Any] = {
        "tasks": {},
        "summary": {},
        "per_item_correct_bits": {f: {} for f in formats},
        "elapsed_s": round(elapsed_prev + (time.time() - t0), 1),
        "peak_rss_gb": round(peak_rss_gb(), 3),
    }
    corr_vecs: Dict[str, Dict[str, List[int]]] = {f: {} for f in formats}

    for tname, items in tasks.items():
        results["tasks"][tname] = {"n_samples": len(items), "metric": "acc_norm" if items[0]["norm"] else "acc", "by_format": {}}
        for f in formats:
            vec: List[int] = []
            for iidx, item in enumerate(items):
                c_scores = []
                for cidx, (_ctx, cont) in enumerate(item["choices"]):
                    ll = scores[f][f"{tname}|{iidx}|{cidx}"]
                    val = ll / max(1, len(cont.encode("utf-8"))) if item["norm"] else ll
                    c_scores.append(val)
                vec.append(1 if int(np.argmax(c_scores)) == item["gold"] else 0)
            corr_vecs[f][tname] = vec
            results["per_item_correct_bits"][f][tname] = "".join(str(b) for b in vec)
            results["tasks"][tname]["by_format"][f] = round(100.0 * sum(vec) / len(items), 2)

    bf16_avg = statistics.mean([results["tasks"][t]["by_format"]["bf16_ref"] for t in tasks])
    for f in formats:
        vals = [results["tasks"][t]["by_format"][f] for t in tasks]
        results["summary"][f] = {
            "avg_5task_pct": round(statistics.mean(vals), 2),
            "delta_vs_bf16_pp": round(statistics.mean(vals) - bf16_avg, 2),
            "per_task": {t: results["tasks"][t]["by_format"][f] for t in tasks},
        }

    # Exact two-sided McNemar + 10,000-resample paired bootstrap
    paired_zs: Dict[str, Any] = {}
    for cand in PRIMARY_CANDIDATES:
        paired_zs[cand] = {}
        for comp in COMPARATORS:
            if comp == cand:
                continue
            paired_zs[cand][comp] = paired_bootstrap_zeroshot(corr_vecs[cand], corr_vecs[comp])
    results["paired_stats_mcnemar_boot10k"] = paired_zs

    return results


def ensure_in_sample_model(model_name: str, models_root: Path) -> Path:
    if model_name not in ALLOWED_IN_SAMPLE_MODELS:
        raise SystemExit(
            f"REFUSED: '{model_name}' is NOT in ALLOWED_IN_SAMPLE_MODELS={ALLOWED_IN_SAMPLE_MODELS}. "
            "Unseen models (14B/Mistral/etc.) and Llama/Gemma are strictly forbidden in Cloud-2a!"
        )
    mdir = models_root / model_name
    if (mdir / "config.json").exists():
        return mdir
    repo_id = HF_REPO_MAP[model_name]
    print(f"[Download] Fetching in-sample model {repo_id} -> {mdir} ...", flush=True)
    mdir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(mdir),
        allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "tokenizer*"],
    )
    return mdir


def run_model_cloud2a(
    model_name: str,
    device: torch.device,
    work_dir: Path,
    out_dir: Path,
    wt2_parquet: Optional[Path],
    zs_samples: int = 500,
) -> Path:
    if model_name not in ALLOWED_IN_SAMPLE_MODELS:
        raise SystemExit(f"REFUSED non-in-sample model: {model_name}")

    slug = model_name.lower().replace(".", "").replace("-", "_")
    model_dir = ensure_in_sample_model(model_name, work_dir / "models")
    ds_cache = work_dir / "datasets_cache"
    mse_cache_dir = work_dir / "_mse_cache" / slug
    wt2_ckpt = work_dir / f"ckpt_cloud2a_{slug}_wt2_full.json"
    zs_ckpt = work_dir / f"ckpt_cloud2a_{slug}_zs{zs_samples}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"results_cloud2a_{slug}.json"

    is_7b = ("7B" in model_name)
    is_cuda = (device.type == "cuda")
    wt2_macro = (73 if is_cuda else 24) if is_7b else (73 if is_cuda else 40)
    wt2_micro = (12 if is_cuda else 2) if is_7b else (16 if is_cuda else 4)
    zs_tok_cap = 150000 if is_cuda else (58000 if is_7b else 95000)
    zs_micro = (128 if is_cuda else 32) if is_7b else (128 if is_cuda else 64)

    print(f"\n================ CLOUD-2A IN-SAMPLE EVAL: {model_name} (12 formats, WT2=146/146, ZS=5x{zs_samples}) ================", flush=True)
    wt2_res = eval_wikitext2_full_cloud2a(
        model_name, model_dir, wt2_parquet, ds_cache, CLOUD2A_FORMATS, device, mse_cache_dir, wt2_ckpt,
        macro_batch=wt2_macro, micro_bs=wt2_micro,
    )
    tasks = load_zeroshot_tasks_safe(ds_cache, n_per_task=zs_samples)
    zs_res = eval_zeroshot_500_cloud2a(
        model_name, model_dir, tasks, CLOUD2A_FORMATS, device, mse_cache_dir, zs_ckpt,
        max_tokens_per_chunk=zs_tok_cap, micro_bs=zs_micro,
    )

    final = {
        "schema_version": "corvel-cvgemv-r18-cloud2a-in-sample-v1",
        "scope": "in_sample_only",
        "unseen_models_executed": False,
        "model": model_name,
        "hf_repo": HF_REPO_MAP[model_name],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "formats": CLOUD2A_FORMATS,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "total_elapsed_s": round(wt2_res["elapsed_s"] + zs_res["elapsed_s"], 1),
        "peak_rss_gb": round(max(wt2_res["peak_rss_gb"], zs_res["peak_rss_gb"], peak_rss_gb()), 3),
        "wikitext2": wt2_res,
        "zeroshot": zs_res,
    }
    out_path.write_text(json.dumps(final, indent=2) + "\n")
    print(f"=== COMPLETED CLOUD-2A {model_name} -> {out_path} (elapsed={final['total_elapsed_s']}s, peak_rss={final['peak_rss_gb']} GB) ===", flush=True)
    print("  [WT2 FULL 146/146 PPL]:")
    for f, d in wt2_res["perplexity"].items():
        print(f"    {f:32s}: PPL={d['ppl']:7.4f} ({d['delta_ppl_vs_bf16']:+.4f})")
    print(f"  [Zero-Shot 5x{zs_samples}]:")
    for f, s in zs_res["summary"].items():
        print(f"    {f:32s}: avg={s['avg_5task_pct']:5.2f}% ({s['delta_vs_bf16_pp']:+5.2f}pp) | {s['per_task']}")

    shutil.rmtree(mse_cache_dir, ignore_errors=True)
    wt2_ckpt.unlink(missing_ok=True)
    zs_ckpt.unlink(missing_ok=True)
    return out_path


def _self_test_stats() -> None:
    """Fast (<0.1s) deterministic unit test for McNemar, bootstrap, and in-sample allowlist guard."""
    assert abs(exact_mcnemar_two_sided_p(10, 10) - 1.0) < 1e-12
    assert abs(exact_mcnemar_two_sided_p(10, 0) - 2.0 * (0.5 ** 10)) < 1e-12
    assert exact_mcnemar_two_sided_p(0, 0) == 1.0
    pb = paired_bootstrap_ppl([2.0] * 146, [2047] * 146, [2.1] * 146, [2047] * 146, n_boot=2000)
    assert pb["delta_nll_a_minus_b"] < 0 and pb["pct_boot_a_lower_ppl"] == 100.0
    zs = paired_bootstrap_zeroshot({"t1": [1] * 400 + [0] * 100}, {"t1": [1] * 350 + [0] * 150}, n_boot=2000)
    assert zs["pooled_discordant_a_only"] == 50 and zs["pooled_discordant_b_only"] == 0
    assert zs["pooled_mcnemar_exact_p"] < 1e-10
    print("SELF_TEST_STATS_PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(ALLOWED_IN_SAMPLE_MODELS))
    ap.add_argument("--zs-samples", type=int, default=500)
    ap.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "corvel_cloud2a")
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "corvel_cloud2a" / "results")
    ap.add_argument("--wt2-parquet", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test_stats()
        return

    for m in args.models:
        if m not in ALLOWED_IN_SAMPLE_MODELS:
            raise SystemExit(
                f"REFUSED: '{m}' is outside ALLOWED_IN_SAMPLE_MODELS={ALLOWED_IN_SAMPLE_MODELS}. "
                "Unseen models (Qwen2.5-14B, Mistral-7B-v0.3, etc.) and Llama/Gemma are strictly prohibited!"
            )

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Selected compute device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
    for m in args.models:
        run_model_cloud2a(m, device, args.work_dir, args.out_dir, args.wt2_parquet, zs_samples=args.zs_samples)


if __name__ == "__main__":
    main()
