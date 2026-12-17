#!/usr/bin/env python3
"""
Lightweight (< 5s) 3-runtime bit-exact parity & quantizer smoke check for cv-gemv:
  1. Compiles rtl/cv_gemv_ref.c + rtl/cv_gemv_ref_cli.c with cc -std=c11 -O2 -Wall -Wextra -Werror.
  2. Verifies exact int32 output and FNV-1a 64-bit hash parity across C11, Node.js (cv_gemv_ref.mjs),
     and Python (cv_gemv_quant.py) over random, edge-range, SKIP_ZERO, and saturation cases.
  3. Checks cv_gemv_quant.py 4-bit quantizers (corvel, nvfp4, mxfp4, int4-g128, act-int8) for finiteness & SQNR.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RTL = ROOT / "rtl"
sys.path.insert(0, str(RTL))

from cv_gemv_quant import (  # noqa: E402
    cv_gemv_ref_py,
    fnv64_i32,
    quant_act_int8,
    quant_int4_g32_corvel_parts,
    quant_mxfp4,
    quant_nvfp4,
    quant_rtn_int4,
    sqnr_db,
    write_fixture_txt,
)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="cv_gemv_smoke_") as td:
        tdir = Path(td)
        cli = tdir / "cv_gemv_ref_cli"
        comp = subprocess.run(
            [
                "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                str(RTL / "cv_gemv_ref.c"),
                str(RTL / "cv_gemv_ref_cli.c"),
                "-o", str(cli),
            ],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0 or comp.stderr.strip():
            print("FAIL: C11 compile failed:", comp.stderr, file=sys.stderr)
            return 1

        rng = np.random.default_rng(20261203)
        cases = []

        # Case 1: Random nominal matrix (skip_zero=0)
        rows, groups = 16, 4
        cases.append((
            "random_dense", rows, groups, 0,
            rng.integers(-8, 8, size=(rows, groups * 32), dtype=np.int8),
            rng.integers(0, 256, size=(rows, groups), dtype=np.uint8),
            rng.integers(-8, 8, size=(rows, groups), dtype=np.int8),
            rng.integers(-128, 128, size=(groups * 32,), dtype=np.int8),
            np.zeros(groups, dtype=np.uint8),
        ))

        # Case 2: Sparse group skipping (skip_zero=1)
        gz = np.array([0, 1, 0, 1], dtype=np.uint8)
        cases.append((
            "sparse_skip_zero", rows, groups, 1,
            rng.integers(-8, 8, size=(rows, groups * 32), dtype=np.int8),
            rng.integers(0, 256, size=(rows, groups), dtype=np.uint8),
            rng.integers(-8, 8, size=(rows, groups), dtype=np.int8),
            rng.integers(-128, 128, size=(groups * 32,), dtype=np.int8),
            gz,
        ))

        # Case 3: Positive & negative int32 saturation boundary stress (160 groups > 2^31 / 15.67M)
        s_rows, s_groups = 2, 160
        q_sat = np.empty((s_rows, s_groups * 32), dtype=np.int8)
        q_sat[0, :] = 7
        q_sat[1, :] = -8
        z_sat = np.empty((s_rows, s_groups), dtype=np.int8)
        z_sat[0, :] = -8
        z_sat[1, :] = 7
        s_sat = np.full((s_rows, s_groups), 255, dtype=np.uint8)
        x_sat = np.full((s_groups * 32,), 127, dtype=np.int8)
        cases.append((
            "saturation_bounds", s_rows, s_groups, 0,
            q_sat, s_sat, z_sat, x_sat, np.zeros(s_groups, dtype=np.uint8),
        ))

        for name, r, g, skip, q, s, z, x, gz_arr in cases:
            fx = tdir / f"{name}.txt"
            write_fixture_txt(fx, r, g, skip, q, s, z, x, gz_arr)

            py_y = cv_gemv_ref_py(r, g, skip, q, s, z, x, gz_arr)
            py_fnv = fnv64_i32(py_y)

            c_proc = subprocess.run([str(cli), str(fx)], capture_output=True, text=True, check=True)
            c_res = json.loads(c_proc.stdout)

            js_proc = subprocess.run(["node", str(RTL / "cv_gemv_ref.mjs"), str(fx)], capture_output=True, text=True, check=True)
            js_res = json.loads(js_proc.stdout)

            assert c_res["status"] == 0 and js_res["status"] == 0, (name, c_res["status"], js_res["status"])
            assert c_res["y"] == py_y == js_res["y"], f"Mismatch in {name}"
            assert c_res["y_fnv64"] == py_fnv == js_res["y_fnv64"], f"FNV64 mismatch in {name}"
            print(f"[PASS] {name:18s} rows={r:2d} groups={g:3d} skip={skip} fnv64={py_fnv}")

        # Case 4: Verify saturation hit exact INT32_MAX / INT32_MIN
        assert py_y == [2147483647, -2147483648], py_y

        # Case 5: Quantizer sanity check
        W = (rng.standard_normal((64, 256)) * 0.05).astype(np.float32)
        X = (rng.standard_normal((8, 256)) * 0.5).astype(np.float32)
        Rr, si, zp, q4, w_corvel = quant_int4_g32_corvel_parts(W)
        w_nv = quant_nvfp4(W)
        w_mx = quant_mxfp4(W)
        w_g128 = quant_rtn_int4(W, 128)
        a_s, xq = quant_act_int8(X)
        for label, mat in (("corvel_g32", w_corvel), ("nvfp4", w_nv), ("mxfp4", w_mx), ("int4_g128", w_g128)):
            assert np.all(np.isfinite(mat)), label
            s_db = sqnr_db(W, mat)
            assert s_db > 15.0, (label, s_db)
            print(f"[PASS] quant_{label:10s} sqnr={s_db:.2f} dB")
        assert Rr.shape == (64,) and si.shape == (64, 8) and zp.shape == (64, 8) and q4.shape == (64, 256)
        assert a_s.shape == (8,) and xq.shape == (8, 256)

    print("CV_GEMV_SMOKE_PARITY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
