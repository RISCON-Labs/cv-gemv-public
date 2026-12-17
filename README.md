# Corvel CV-GEMV r18 (`cv-gemv`)

Bit-exact W4A8-G32 streaming decode GEMV RTL IP (`core_r18.sv` and `core_r18_g32sh.sv`), apples-to-apples 256-MAC comparator RTL (`nvfp4_e2m1_e4m3_mac256.sv`, `mxfp4_e2m1_mac256.sv`, `int4_g128_mac256.sv`), 3-runtime bit-exact software reference oracles (C11, ES2022 Node.js, Python/NumPy), CBMC bounded model checking harnesses, and quantization evaluation scripts from the Corvel hardware research track at RISCON Co., Ltd.

- **License**: Dual-licensed under `MIT OR Apache-2.0` (`Copyright (c) 2026 RISCON Co., Ltd.`).
- **Evaluation Status**: **Pre-Lock (`not_met` for SOTA pending unseen blind evaluation)** — local formal/RTL verification, partial OpenROAD `6_final.spef` PPA measurements, and in-sample `Qwen2.5-3B`/`7B` measurements are complete; independent blind evaluation on unseen models (`Qwen2.5-14B`, `Mistral-7B-v0.3`) and unseen corpus (`allenai/c4`) has **not** been executed (`unseen_models_executed: false`).

---

## Architecture Overview

`core_r18.sv` implements the exact W4A8-G32 integer GEMV contract:

```text
acc[r] = sat32( sum_{g=0..GROUPS-1, !skip} s[r,g] * sum_{k=0..31} (q[r,32g+k] - z[r,g]) * x[32g+k] )
```

with 4-bit signed weights `q in [-8, 7]`, 4-bit signed zero-points `z in [-8, 7]`, 8-bit unsigned group scales `s in [0, 255]`, and 8-bit signed activations `x in [-128, 127]`.

Key microarchitectural components in `core_r18.sv`:
1. Column-shared 2-bit pair decomposition (`{0, +x, +2x, +3x}` and `{0, +x, -2x, -x}` shared across `P=16` rows).
2. Unified 33-operand 3:2 CSA carry-save pipeline cut (`PAIR_REG=2`).
3. Single shared Stage-2 group adder per row and `M=P/2=8` time-shared 33-bit row-accumulator adders with non-reset `row_acc` registers (`0 $mem_v2`, `0 $dlatch`).
4. Column-shared zero-point correction multiples and `out_valid`-gated `sat32` output saturation.

`core_r18_g32sh.sv` extends `core_r18.sv` with a zero-calibration 3-bit per-group activation shift (`query_shift[2:0]`, `+0.0059 b/MAC` -> `M3 = 4.8809 b/MAC`, zero FP32 arithmetic) using the adder-free rounded arithmetic right-shift identity `((x + 2^(k-1)) >>> k) == (x >>> k) + x[k-1]`.

---

## Verified Claims (Evidence in `results/`)

### 1. Formal, CBMC, and Dual-Simulator RTL Lockstep
- **C11 / Node.js / Python Reference Parity**: Bit-exact match (including `sat32` saturation and `SKIP_ZERO` sparsity) verified by `tests/smoke_parity.py`.
- **Yosys 0.70 Formal LEC & Structural Audit**: `0` unproven `$equiv`, `0 $dlatch`, `0 $mem_v2` on `core_r18.sv` (`PAIR_REG=0..3`) and `core_r18_g32sh.sv` (`PAIR_REG=2, 3`).
- **CBMC 6.11.0 Proofs**: `cbmc/harness_cv_gemv_ref.c` (4 proofs pass, 2 fault-injection negative controls fail as expected) and `cbmc/harness_g32sh_round_shift.c` (exhaustive over all 25-bit signed `x` and `k in 0..7`, plus fault injection).
- **Comparator RTL Parity**: `mxfp4_e2m1_mac256.sv`, `nvfp4_e2m1_e4m3_mac256.sv`, and `int4_g128_mac256.sv` implement 5-stage IEEE-754 RNE FP32 pipelines verified to `0` ULP against software reference on `Qwen2.5-0.5B` L12 `down_proj` (`1,792/1,792` outputs).

### 2. Post-Route OpenROAD `6_final.spef` + Verilator Gate-Level SAIF PPA (`SETUP_SLACK_MARGIN=0`)
Measured with pinned `openroad/orfs@sha256:9aeafa602de8317ea294ec24b95755437546111a08e4e1bce452339401da14b2` on `Qwen2.5-0.5B` L12 `mlp.down_proj` (`896x4864`, 2-token Verilator 5.052 gate-level SAIF, `99.999%` pin annotation; see `results/cloud1_6final_ppa_all5.json`):

| PDK (`SETUP_SLACK_MARGIN=0`) | Design (`256 MACs/cyc`) | Stdcell Area (µm²) | Setup WS (ns) / Viols | Core `fmax` (MHz) | DRC | Power (mW) | `M1` (GMAC/s/mm²) | `M2` (pJ/MAC) | `M3` (b/MAC) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ASAP7 7nm (`1.0 GHz`) | `cv_gemv_r18_g32sh_p16t16` | 6,548.91 | +0.0068 (0) | 1,006.84 | 0 | 29.768 | 38,088.15 | 0.119358 | 4.8809 |
| ASAP7 7nm (`1.0 GHz`) | `cv_gemv_r18_p16t16` | 6,399.77 | -0.0041 (1 I/O) | 1,033.16 | 0 | 29.266 | 38,816.61 | 0.117347 | 4.8750 |
| ASAP7 7nm (`1.0 GHz`) | `mxfp4_e2m1_mac256` | 8,288.28 | -0.1851 (145) | 843.81 | 0 | 34.834 | 25,476.15 | 0.139223 | 4.7500 |
| ASAP7 7nm (`1.0 GHz`) | `nvfp4_e2m1_e4m3_mac256` | 11,643.60 | -0.2425 (410) | 804.80 | 0 | 45.558 | 17,185.87 | 0.183254 | 5.0000 |
| ASAP7 7nm (`1.0 GHz`) | `int4_g128_mac256` *(partial)* | 6,876.09 | -0.2053 (47) | N/A | 0 | N/A | N/A | N/A | 4.6563 |
| Nangate45 (`250 MHz`) | `cv_gemv_r18_g32sh_p16t16` | 80,706.50 | +2.1600 (0) | 667.20 | 0 | 42.493 | 772.66 | 0.681518 | 4.8809 |
| Nangate45 (`250 MHz`) | `cv_gemv_r18_p16t16` | 79,027.50 | +2.1100 (0) | 664.01 | 0 | 41.633 | 789.08 | 0.667724 | 4.8750 |
| Nangate45 (`250 MHz`) | `nvfp4_e2m1_e4m3_mac256` | 128,818.00 | +1.3600 (0) | 378.20 | 0 | 58.173 | 482.54 | 0.935995 | 5.0000 |

Pairwise `cv_gemv_r18_g32sh_p16t16` vs `nvfp4_e2m1_e4m3_mac256` (3/3 dominance on `M1`, `M2`, `M3` in both PDKs):
- ASAP7 7nm: `-43.76%` area, `+121.62%` `M1`, `-34.87%` `M2`, `-2.38%` `M3`, `+25.10%` `fmax`.
- Nangate45 45nm: `-37.35%` area, `+60.12%` `M1`, `-27.19%` `M2`, `-2.38%` `M3`, `+76.41%` `fmax`.

### 3. In-Sample Full-Split Quantization (`Qwen2.5-3B`, `results/results_cloud2a_qwen25_3b.json`)
Full WikiText-2 test split (`146/146` windows, `299,008` tokens) + `5x500` zero-shot tasks, zero calibration data:
- `bf16_ref`: `8.0321` PPL, `66.84%` ZS avg.
- `int4_g32_corvel_mse_w4a8_g32sh`: **`8.4610` PPL** (`+0.4289` vs BF16), `23.22 dB` 252-layer output SQNR, `66.40%` ZS avg.
- Paired 10,000-resample bootstrap WT2 PPL deltas vs `int4_g32_corvel_mse_w4a8_g32sh`:
  - vs `nvfp4_w4a8_g32sh` (`8.4948`): `-0.03382 [-0.05177, -0.01563]` (`p=0.0006`).
  - vs `nvfp4_w4a16` (`8.4789`): `-0.01790 [-0.03559, -0.00001]` (`p=0.050`).
  - vs `mxfp4_w4a16` (`8.8588`): `-0.39781 [-0.42641, -0.36992]` (`p<1e-4`).
  - vs `int4_g128_rtn_w4a16` (`8.9631`): `-0.50213 [-0.53937, -0.46543]` (`p<1e-4`).

---

## Explicit Non-Claims & Limitations

1. **Not SOTA-Certified Yet (`not_met`)**: Unseen blind generalization (`Qwen/Qwen2.5-14B` and `mistralai/Mistral-7B-v0.3` on `allenai/c4` validation `64x2048`) has not been executed yet; `llm_eval/run_unseen_eval.py` is provided for independent post-lock verification.
2. **Incomplete Cloud Matrix**: `7/10` PnR runs finished full `M2` power (`8/10` finished `6_final` + `0 DRC` + GL parity); `asap7/int4_g128_mac256` OpenSTA power and `nangate45/{mxfp4_e2m1_mac256, int4_g128_mac256}` were not completed under cloud budget caps.
3. **`core_r18.sv` ASAP7 Timing Margin**: At `SETUP_SLACK_MARGIN=0` on ASAP7 1.0 GHz, `cv_gemv_r18_g32sh_p16t16` closed with `+6.79 ps` (`0` violations), whereas baseline `cv_gemv_r18_p16t16` had 1 I/O setup violation (`-4.10 ps`, core `fmax=1,033.16 MHz`).
4. **Zero-Shot Parity on `Qwen2.5-3B`**: On `5x500` zero-shot tasks, `corvel_mse_w4a8_g32sh` (`66.40%`) trailed `nvfp4_w4a8_g32sh` (`67.20%`, `-0.80pp`, McNemar `p=0.206`, non-significant) and `nvfp4_w4a16` (`66.84%`, `-0.44pp`, `p=0.523`, non-significant), while beating `int4_g128_rtn_w4a16` (`+1.40pp`, `p=0.0401`).
5. **Partial `Qwen2.5-7B` Recovery**: Full `146/146` WT2 PPL for the four primary formats (`bf16_ref=6.8504`, `corvel_g32sh=7.0710`, `nvfp4_w4a16=7.0815`, `nvfp4_g32sh=7.0856`) completed in logs, but the 7B 12-format JSON, 10k bootstrap CI, and 7B zero-shot suite were interrupted by budget auto-termination before local retrieval.
6. **Research PDKs & Compute-Core Scope**: ASAP7 (7nm predictive) and Nangate45 (45nm open cell library) are academic research PDKs, not commercial foundry tapeout signoff; `M1`/`M2` measure compute-core RTL/netlist energy only and exclude SRAM/HBM/LPDDR memory hierarchy power.
7. **External Datasets/Models Not Vendored**: HuggingFace weights and corpora are not redistributed in this repository.

---

## Quickstart Verification

```bash
# 1. Build C11 reference oracle and verify bit-exact 3-runtime parity (C11 / Node.js / Python)
python3 tests/smoke_parity.py

# 2. Optional: lint SystemVerilog RTL with Verilator (P=16, T=16 target configuration)
verilator --lint-only -GP=16 -GT=16 -Wno-WIDTHTRUNC -Wno-WIDTHEXPAND -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-UNOPTFLAT rtl/core_r18.sv
verilator --lint-only -GP=16 -GT=16 -Wno-WIDTHTRUNC -Wno-WIDTHEXPAND -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-UNOPTFLAT rtl/core_r18_g32sh.sv

# 3. Optional: verify CBMC arithmetic & rounded-shift proofs (requires cbmc)
cbmc cbmc/harness_g32sh_round_shift.c --function proof_g32sh_identity_exhaustive --bounds-check --signed-overflow-check

# 4. Verify repository file digests
shasum -a 256 -c SHA256SUMS.txt
```

**Verilator `-Wno-UNOPTFLAT` note:** `.github/workflows/ci.yml` passes `-Wno-UNOPTFLAT` to Verilator 5.032 because unpacked combinational reduction-tree arrays in `rtl/core_r18.sv` (and `rtl/core_r18_g32sh.sv`, e.g., `choice` and `tile_tree.v`) feed earlier tree levels into later indices of the same array, triggering Verilator's conservative whole-array `UNOPTFLAT` lint warning without altering simulation semantics. Independent Yosys 0.70 formal LEC and structural audits confirm `0` latches (`$dlatch`), `0` combinational loops, and `0` unproven `$equiv` mismatches.
