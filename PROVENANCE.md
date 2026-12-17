# Provenance & Clean-Room Audit Record — `cv-gemv`

## Authorship & Chronology
- **Author / Rights Holder**: RISCON Co., Ltd. (`Copyright (c) 2026 RISCON Co., Ltd.`)
- **License**: `MIT OR Apache-2.0`
- **Creation Timeline**:
  - Parent Corvel hardware research repository initialized: `2026-10-25`
  - First CV-GEMV RTL & reference commit: `2026-11-06`
  - Revision `r18` (`core_r18.sv`, `core_r18_g32sh.sv`, comparator RTL, evaluation scripts): `2026-12-03` to `2026-12-04`
  - Pre-Oct 2026 files in repository: **0**
  - Overlap with legacy commercial datasets/entities: **0**

## Verbatim vs. Sanitized Files
All core SystemVerilog RTL modules and reference kernels are copied **byte-for-byte verbatim** from the frozen `r18` archive:
- `rtl/core_r18.sv` (`67fcc9f4c5d3939d372aa84e5418666c9061abe5d96199bf907c4e605d91da6c`)
- `rtl/core_r18_g32sh.sv` (`636edd3694fbab50fdf3fb09aeda72685deaa9ecb73cc7aeee6ed9e1dc1b3205`)
- `rtl/core_r17.sv` (`761a7ccebe4eedd822278e7366fc63bfd9007cb6adb094991ceb2b7b275f87f9`)
- `rtl/int4_g128_mac256.sv` (`1d104d959ba74caf2fab461a3a3cafaf4b417089803367d3f17d454ddb6595bd`)
- `rtl/mxfp4_e2m1_mac256.sv` (`32fa6b58cb23c709eb9b60c44fbe9d4dde2cf92f3e16c60d8d382cc27d6364ba`)
- `rtl/nvfp4_e2m1_e4m3_mac256.sv` (`fea3a66cdeb6d7d0c70839485b019490573149048546f9b37d93db37b59ec5d8`)
- `rtl/cv_gemv_ref.h` (`fd5041eefb423aaf647e696d95c2473ade93ab3a80e4c63754275e3b68fe2192`)
- `rtl/cv_gemv_ref.c` (`3f7d55e27417bc07f5461aee345a145c39019123c5e943e86a53170cf0ab0f56`)
- `rtl/cv_gemv_ref_cli.c` (`8a527e22fcfec69c43595e7d9d6741726801af74b975c6b993c84d6bb2b56e32`)
- `rtl/cv_gemv_ref.mjs` (`05af6fe939057c16e598b9270d8349a55f09324817797bb86c188166c01b56aa`)
- `rtl/cv_gemv_quant.py` (`112b7884bbd9ce7ff878396bead0560f5b8053e2ae08a0f7fa2d57c9a26cb522`)

Minimal clean-room sanitization applied to helper/eval scripts:
- `rtl/corvel_rtl_runner.py`: replaced hardcoded local workspace path and Homebrew binary path with repo-relative `Path(__file__).resolve().parents[1]` and `shutil.which("verilator")`.
- `cbmc/harness_cv_gemv_ref.c`: updated relative include path to `../rtl/cv_gemv_ref.h`.
- `llm_eval/quant_ops.py`: replaced hardcoded self-test `sys.path` with repo-relative `rtl/`.
- `llm_eval/run_cloud2a_in_sample.py`, `llm_eval/run_unseen_eval.py`: replaced `/tmp/...` default paths with `tempfile.gettempdir()` and replaced internal policy numbering with neutral descriptions.
- `results/cloud1_6final_ppa_all5.json`: stripped internal cloud VM hostname and local read-only file path.

Excluded internal files (not staged):
- Cloud VM SSH/SCP orchestration shell scripts (`pnr/run_*_vm.sh`, `pnr/run_cloud1_*.sh`, `pnr/resume_cloud1_finish.sh`, `pnr/measure_grt_power.sh`, `llm_eval/run_cloud2a_aws_vm.sh`).
- Raw intermediate `work/` build directories, `.venv/`, and duplicate `core_r17_ref.sv`.

## External Dependencies & Third-Party Attribution (None Vendored)
No third-party source code, PDK files, model weights, or benchmark datasets are vendored into this repository.

| Component | Role | License | Redistribution Status |
|---|---|---|---|
| `NumPy` | Python reference & quantization arrays | BSD-3-Clause | External (`pip`) |
| `PyTorch` | Optional GPU/CPU LLM quantization evaluation | BSD-3-Clause | External (`pip`) |
| `HuggingFace transformers / datasets / safetensors / huggingface_hub` | Optional LLM evaluation & model loading | Apache-2.0 | External (`pip`) |
| `Node.js` | Independent ES2022 JS reference oracle | MIT | External runtime |
| `Verilator` (`5.052`) | Optional RTL lint & simulation | LGPL-3.0 / Artistic-2.0 | External tool |
| `Yosys` (`0.70`) | Optional formal LEC & synthesis | ISC | External tool |
| `Icarus Verilog` (`13.0`) | Optional dual-simulator netlist check | GPL-2.0+ | External tool |
| `CBMC` (`6.11.0`) | Optional C bounded model checking | BSD-4-Clause | External tool |
| `OpenROAD-flow-scripts (ORFS)` | Optional post-route `6_final.spef` PPA flow | BSD-3-Clause | External Docker image |
| `ASAP7` (ASU/Arm) | 7nm predictive research PDK inside ORFS | BSD-3-Clause | External (inside ORFS) |
| `Nangate45` (NCSU/Si2) | 45nm open research PDK inside ORFS | FreePDK45 / Open Cell Library | External (inside ORFS) |
| `Qwen/Qwen2.5-{0.5B,3B,7B,14B}`, `mistralai/Mistral-7B-v0.3` | Optional LLM evaluation weights | Apache-2.0 | External (user-fetched) |
| `Salesforce/wikitext` (WikiText-2), `allenai/c4` | Optional evaluation corpora | CC-BY-SA-3.0 / ODC-By | External (user-fetched) |
