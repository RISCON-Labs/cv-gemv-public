#!/usr/bin/env python3
"""
Standalone Reproducible Post-Lock External Blind Evaluation Harness for Corvel CV-GEMV r18 + G32-Shift.

IMPORTANT:
  - Reserved for POST-LOCK non-Gemini blind adjudication ONLY.
  - Supports ANY HuggingFace Qwen2 / Mistral / Qwen3 causal LM (strictly forbids Llama/Gemma per evaluation scope policy)
    on WikiText-2 (full 146/146 test split) and/or unseen allenai/c4 validation split (e.g. 64x2048),
    using macro-batched single-pass layer streaming (peak CPU RSS <= 6 GB even for 14B models on L40S!).
  - Uses score_nll_per_window (single final RMSNorm inside stream_forward_cached — NO double RMSNorm!)
    and outputs 10,000-resample paired bootstrap 95% CIs for Delta-PPL and Delta-NLL.

Example 1-line post-lock execution command (non-Gemini evaluator on CUDA GPU):
  python3 llm_eval/run_unseen_eval.py --model Qwen/Qwen2.5-14B --dataset c4 --windows 64 --seqlen 2048 --out results/unseen_qwen25_14b_c4.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_cloud2a_in_sample import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    COMPARATORS,
    PRIMARY_CANDIDATES,
    _empty_cache,
    paired_bootstrap_ppl,
    score_nll_per_window,
    stream_forward_cached,
)
from stream_qwen2 import peak_rss_gb

FORBIDDEN_SUBSTRINGS = ("llama", "gemma")

DEFAULT_FORMATS = [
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


def load_eval_tokens(dataset_name: str, tokenizer, seqlen: int, max_windows: int) -> torch.Tensor:
    if dataset_name == "wikitext2":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(x for x in ds["text"] if x)
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    elif dataset_name == "c4":
        ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        chunks = []
        need_chars = (max_windows + 2) * seqlen * 6
        got = 0
        for row in ds:
            t = row.get("text", "").strip()
            if len(t) >= 400:
                chunks.append(t)
                got += len(t)
                if got >= need_chars:
                    break
        ids = tokenizer("\n\n".join(chunks), return_tensors="pt", add_special_tokens=False).input_ids[0]
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    n_avail = ids.numel() // seqlen
    n_use = n_avail if max_windows <= 0 else min(max_windows, n_avail)
    return ids[: n_use * seqlen].view(n_use, seqlen).contiguous()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo ID or local model dir (no Llama/Gemma)")
    ap.add_argument("--dataset", default="c4", choices=["wikitext2", "c4"])
    ap.add_argument("--windows", type=int, default=64, help="0 = full split (wikitext2) or 64 (c4)")
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--macro-batch", type=int, default=16)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--cache-dir", default=str(Path(tempfile.gettempdir()) / "corvel_unseen_models"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    low = args.model.lower()
    if any(b in low for b in FORBIDDEN_SUBSTRINGS):
        raise SystemExit(f"BLOCKED per evaluation scope policy: forbidden model family in {args.model}")

    t0 = time.time()
    p = Path(args.model)
    if p.exists():
        model_dir = p
    else:
        model_dir = Path(snapshot_download(
            repo_id=args.model,
            local_dir=str(Path(args.cache_dir) / args.model.replace("/", "__")),
            ignore_patterns=["*.bin", "*.pt", "original/*"],
        ))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    max_w = args.windows if args.windows > 0 else (0 if args.dataset == "wikitext2" else 64)
    input_ids = load_eval_tokens(args.dataset, tok, args.seqlen, max_w)
    n_win = input_ids.shape[0]
    print(f"[PostLockUnseenEval] model={args.model} dataset={args.dataset} windows={n_win}x{args.seqlen} device={device}", flush=True)

    mse_cache_dir = Path(args.cache_dir) / "_mse_cache" / args.model.replace("/", "__")
    per_win_nll: Dict[str, List[float]] = {f: [] for f in DEFAULT_FORMATS}
    per_win_tok: Dict[str, List[int]] = {f: [] for f in DEFAULT_FORMATS}
    sqnr_summary: Dict[str, Any] = {}

    for start in range(0, n_win, args.macro_batch):
        end = min(n_win, start + args.macro_batch)
        batch_ids = input_ids[start:end]
        need_sqnr = (start == 0)
        H_by, sqnr_all = stream_forward_cached(
            model_dir=model_dir, input_ids_cpu=batch_ids, formats=DEFAULT_FORMATS,
            device=device, mse_cache_dir=mse_cache_dir,
            micro_bs=args.micro_bs, compute_dtype=compute_dtype,
            collect_sqnr=need_sqnr,
        )
        nll_win_map = score_nll_per_window(model_dir, H_by, batch_ids, device, compute_dtype=compute_dtype, win_chunk=2)
        for f, (ns_l, nt_l) in nll_win_map.items():
            per_win_nll[f].extend(ns_l)
            per_win_tok[f].extend(nt_l)
        if need_sqnr:
            for f, rows in sqnr_all.items():
                ws = [r["weight_sqnr_db"] for r in rows]
                os_ = [r["output_sqnr_db"] for r in rows]
                sqnr_summary[f] = {
                    "layers": len(rows),
                    "mean_weight_sqnr_db": round(statistics.mean(ws), 4),
                    "mean_output_sqnr_db": round(statistics.mean(os_), 4),
                }
        del H_by
        gc.collect()
        _empty_cache(device)
        print(f"  windows {start:3d}..{end:3d}/{n_win} (rss={peak_rss_gb():.2f}GB)", flush=True)

    shutil.rmtree(mse_cache_dir, ignore_errors=True)

    ppl_out: Dict[str, Dict[str, Any]] = {}
    ref_ppl = math.exp(sum(per_win_nll["bf16_ref"]) / sum(per_win_tok["bf16_ref"]))
    for fmt in DEFAULT_FORMATS:
        mean_nll = sum(per_win_nll[fmt]) / sum(per_win_tok[fmt])
        ppl = math.exp(mean_nll)
        ppl_out[fmt] = {
            "ppl": round(ppl, 5),
            "mean_nll": round(mean_nll, 6),
            "delta_ppl_vs_bf16": round(ppl - ref_ppl, 5),
            "delta_pct_vs_bf16": round(100.0 * (ppl - ref_ppl) / ref_ppl, 4),
            "tokens_scored": sum(per_win_tok[fmt]),
        }
        print(f"  {fmt:34s} | PPL={ppl:7.4f} ({ppl - ref_ppl:+7.4f})", flush=True)

    paired_stats: Dict[str, Any] = {}
    for cand in PRIMARY_CANDIDATES:
        paired_stats[cand] = {}
        for comp in COMPARATORS:
            if comp == cand:
                continue
            paired_stats[cand][comp] = paired_bootstrap_ppl(
                per_win_nll[cand], per_win_tok[cand],
                per_win_nll[comp], per_win_tok[comp],
                n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "schema_version": "corvel-cvgemv-r18-postlock-unseen-v1",
        "model": args.model, "dataset": args.dataset, "windows": n_win, "seqlen": args.seqlen,
        "device": str(device), "elapsed_s": round(time.time() - t0, 1),
        "peak_rss_gb": round(peak_rss_gb(), 3),
        "perplexity": ppl_out,
        "paired_bootstrap_10k": paired_stats,
        "per_window_nll": {f: [round(x, 6) for x in per_win_nll[f]] for f in DEFAULT_FORMATS},
        "sqnr_summary": sqnr_summary,
    }, indent=2) + "\n")
    print(f"SAVED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
