#!/usr/bin/env python3
"""
Corvel CV-GEMV r16 Dual-Simulator RTL Runner (Verilator 5.052 raw SV + Icarus Verilog 13.0
Yosys-synthesized netlist) + 3-Runtime Software Oracle Parity (C11 / Node.js / Python).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from cv_gemv_quant import cv_gemv_ref_py, fnv64_i32, write_fixture_txt

CW = Path(__file__).resolve().parents[1]

TB_TEMPLATE = r"""`timescale 1ns/1ps
module tb;
  localparam integer ROWS=@ROWS@, COLS=@COLS@, P=@P@, T=@T@;
  localparam integer PAIR=@PAIR@, SKIP=@SKIP@, TELEM=@TELEM@, CMDS=@CMDS@;
  localparam integer TPG=32/T, GROUPS=COLS/32, TILES=COLS/T, B=ROWS/P;
  localparam integer DEPTH=B*TILES, MD=B*GROUPS;
  localparam integer AW=(DEPTH>1?$clog2(DEPTH):1), QAW=(TILES>1?$clog2(TILES):1);
  reg clk=0, rst_n=0, start_valid=0, out_ready=1;
  always #5 clk=~clk;
  wire start_ready, mem_ren, out_valid, out_last, done;
  wire [AW-1:0] mem_addr;
  wire [QAW-1:0] query_addr;
  wire [P*32-1:0] out_data;
  wire [31:0] out_row, cycle_count, read_count, stall_count;
  reg [P*T*4-1:0] weight_rdata=0;
  reg [P*12-1:0] meta_rdata=0;
  reg [T*8-1:0] query_rdata=0;
  reg [GROUPS-1:0] group_zero=0;

  @DUT_INST@

  reg [P*T*4-1:0] weights[0:CMDS*DEPTH-1];
  reg [P*12-1:0] metas[0:CMDS*MD-1];
  reg [T*8-1:0] queries[0:CMDS*TILES-1];
  reg [GROUPS-1:0] zeros[0:CMDS-1];
  reg [0:0] stalls[0:CMDS-1];
  integer cmd=-1, hw=0, hm=0, hq=0;
  always @(posedge clk) if (mem_ren) begin
    if (mem_addr>=DEPTH || query_addr>=TILES) begin
      $display("FAIL_ADDR cmd=%0d mem_addr=%0d query_addr=%0d", cmd, mem_addr, query_addr);
      $finish;
    end
    weight_rdata <= weights[hw+mem_addr];
    query_rdata <= queries[hq+query_addr];
    if (mem_addr%TPG==0) meta_rdata <= metas[hm+mem_addr/TPG];
  end
  integer seen_reads=0, seen_stalls=0, seen_cycles=0, blocks=0;
  reg was_stalled=0;
  reg [P*32-1:0] held_data;
  reg [31:0] held_row;
  reg held_last;
  always @(posedge clk) if (rst_n && cmd>=0) begin
    if (was_stalled && (out_valid!==1'b1 || out_data!==held_data ||
        out_row!==held_row || out_last!==held_last)) begin
      $display("FAIL_STALL_HOLD cmd=%0d", cmd);
      $finish;
    end
    was_stalled = out_valid && !out_ready;
    held_data = out_data; held_row = out_row; held_last = out_last;
    if (start_valid && start_ready) begin
      seen_reads=0; seen_stalls=0; seen_cycles=0; blocks=0;
    end else begin
      if (mem_ren) seen_reads=seen_reads+1;
      if (out_valid && !out_ready) seen_stalls=seen_stalls+1;
      if (!start_ready && !(out_valid && out_last)) seen_cycles=seen_cycles+1;
      if (out_valid && out_ready) begin
        $display("OUT cmd=%0d block=%0d row=%0d last=%0d data=%h",cmd,blocks,out_row,out_last,out_data);
        blocks=blocks+1;
      end
    end
  end
  integer ticks, held;
  initial begin
    $readmemh("@DIR@/weights.hex", weights);
    $readmemh("@DIR@/meta.hex", metas);
    $readmemh("@DIR@/query.hex", queries);
    $readmemh("@DIR@/zero.hex", zeros);
    $readmemh("@DIR@/stall.hex", stalls);
    repeat(3) @(negedge clk); rst_n=1;
    for(cmd=0; cmd<CMDS; cmd=cmd+1) begin
      hw=cmd*DEPTH; hm=cmd*MD; hq=cmd*TILES; group_zero=zeros[cmd];
      if (!start_ready || out_valid) begin
        $display("FAIL_NOT_IDLE cmd=%0d", cmd);
        $finish;
      end
      out_ready = stalls[cmd] ? 0 : 1;
      start_valid=1; @(negedge clk); start_valid=0;
      ticks=0; held=0;
      while(!done && ticks < 8*B*(TILES+64)) begin
        @(negedge clk); ticks=ticks+1;
        if (stalls[cmd]) begin
          if (!out_valid) begin held=0; out_ready=0; end
          else begin held=held+1; out_ready=(held>=4); end
        end else out_ready=1;
      end
      if (!done) begin
        $display("FAIL_TIMEOUT cmd=%0d", cmd);
        $finish;
      end
      $display("END cmd=%0d blocks=%0d reads=%0d stalls=%0d cycles=%0d rtl_reads=%0d rtl_stalls=%0d rtl_cycles=%0d",
        cmd,blocks,seen_reads,seen_stalls,seen_cycles,read_count,stall_count,cycle_count);
    end
    cmd=-1; out_ready=1;
    repeat(3) @(negedge clk);
    if (!start_ready || out_valid) begin
      $display("FAIL_POST_IDLE");
      $finish;
    end
    $display("PASS");
    $finish;
  end
endmodule
"""

DUT_PARAM_INST = """cv_gemv_core #(.ROWS(ROWS),.COLS(COLS),.P(P),.T(T),.PAIR_REG(PAIR),
    .SKIP_ZERO(SKIP),.TELEMETRY(TELEM)) dut(
    .clk(clk),.rst_n(rst_n),.start_valid(start_valid),.start_ready(start_ready),
    .group_zero(group_zero),.mem_ren(mem_ren),.mem_addr(mem_addr),.query_addr(query_addr),
    .weight_rdata(weight_rdata),.meta_rdata(meta_rdata),.query_rdata(query_rdata),
    .out_valid(out_valid),.out_ready(out_ready),.out_data(out_data),.out_row(out_row),
    .out_last(out_last),.done(done),.cycle_count(cycle_count),.read_count(read_count),
    .stall_count(stall_count));"""

DUT_NETLIST_INST = """cv_gemv_core dut(
    .clk(clk),.rst_n(rst_n),.start_valid(start_valid),.start_ready(start_ready),
    .group_zero(group_zero),.mem_ren(mem_ren),.mem_addr(mem_addr),.query_addr(query_addr),
    .weight_rdata(weight_rdata),.meta_rdata(meta_rdata),.query_rdata(query_rdata),
    .out_valid(out_valid),.out_ready(out_ready),.out_data(out_data),.out_row(out_row),
    .out_last(out_last),.done(done),.cycle_count(cycle_count),.read_count(read_count),
    .stall_count(stall_count));"""


def _packed(values: List[int], bits: int) -> int:
    mask = (1 << bits) - 1
    acc = 0
    for i, v in enumerate(values):
        acc |= (int(v) & mask) << (i * bits)
    return acc


def _write_hex(path: Path, values: List[int], bits: int) -> None:
    width = max(1, (bits + 3) // 4)
    path.write_text("".join(f"{v:0{width}x}\n" for v in values), encoding="utf-8")


def _parse_sim_log(text: str, rows: int, p: int, cmds: List[Dict[str, Any]], skip: int, t: int, pair: int) -> Tuple[bool, str, List[Dict[str, Any]]]:
    lines = text.splitlines()
    if "PASS" not in lines:
        fail_lines = [ln for ln in lines if "FAIL" in ln or "Error" in ln]
        return False, f"NO_PASS:{fail_lines[:2]}", []
    outputs: Dict[int, List[Dict[str, int]]] = {}
    ends: Dict[int, Dict[str, int]] = {}
    for ln in lines:
        if ln.startswith("OUT "):
            fields = dict(re.findall(r"(\w+)=([^ ]+)", ln))
            try:
                item = {k: int(v, 16 if k == "data" else 10) for k, v in fields.items()}
            except ValueError:
                return False, f"NONINT_OUT:{ln}", []
            outputs.setdefault(item["cmd"], []).append(item)
        elif ln.startswith("END "):
            ends_item = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", ln)}
            ends[ends_item["cmd"]] = ends_item

    blocks_expected = rows // p
    per_cmd = []
    for ci, c in enumerate(cmds):
        if ci not in outputs or ci not in ends:
            return False, f"MISSING_CMD_{ci}", []
        blks = outputs[ci]
        if len(blks) != blocks_expected:
            return False, f"BAD_BLOCKS_CMD_{ci}:{len(blks)}!={blocks_expected}", []
        got: List[int] = []
        for bi, it in enumerate(blks):
            if (it["block"], it["row"], it["last"]) != (bi, bi * p, int(bi == blocks_expected - 1)):
                return False, f"BAD_ORDER_CMD_{ci}_BLK_{bi}", []
            data_val = it["data"]
            for lane in range(p):
                v = (data_val >> (lane * 32)) & 0xFFFFFFFF
                got.append(v - (1 << 32) if (v & (1 << 31)) else v)
        exp = c["expected_y"]
        if got != exp:
            for r_i, (a, b) in enumerate(zip(got, exp)):
                if a != b:
                    return False, f"MISMATCH_CMD_{ci}_ROW_{r_i}:rtl={a},ref={b}", []
        end = ends[ci]
        exp_reads = blocks_expected * (c["groups"] - c["zero_groups"] if skip else c["groups"]) * (32 // t)
        if end["reads"] != exp_reads:
            return False, f"BAD_READS_CMD_{ci}:got={end['reads']},exp={exp_reads}", []
        if bool(c["stall"]) != (end["stalls"] > 0):
            return False, f"BAD_STALL_CMD_{ci}:{end}", []
        # Check exact cycle formula when no stalls and no skipped groups
        if not c["stall"] and (not skip or c["zero_groups"] == 0):
            tiles = (c["groups"] * 32) // t
            s_tpg = 32 // t
            exp_cyc = blocks_expected * (tiles + (5 if pair == 0 else 6) + s_tpg) - 1
            if end["cycles"] != exp_cyc:
                return False, f"BAD_CYCLES_CMD_{ci}:got={end['cycles']},exp={exp_cyc}", []
        per_cmd.append({
            "cmd": ci,
            "outputs": len(got),
            "y_fnv64": fnv64_i32(got),
            "reads": end["reads"],
            "stalls": end["stalls"],
            "cycles": end["cycles"],
        })
    return True, "OK", per_cmd


def run_rtl_batch(
    rtl_path: Path,
    rows: int,
    cols: int,
    p: int,
    t: int,
    pair: int,
    skip: int,
    commands_raw: List[Dict[str, Any]],
    run_icarus_yosys: bool = True,
    run_3rt_sw: bool = True,
) -> Dict[str, Any]:
    """
    Runs a batch of commands sharing (ROWS, COLS, P, T, PAIR_REG, SKIP_ZERO) through:
      1) 3 independent software oracles (C11, ES2022 Node.js, Pure Python),
      2) Verilator 5.052 on raw SystemVerilog `rtl_path`,
      3) (Optional) Yosys 0.70 flattened synthesis -> Icarus Verilog 13.0 gate-netlist simulation.
    """
    groups = cols // 32
    tiles = cols // t
    blocks = rows // p
    c11_bin = str(CW / "work/build/cv_gemv_ref_c11")
    js_bin = str(CW / "rtl/cv_gemv_ref.mjs")

    wm: List[int] = []
    mm: List[int] = []
    qm: List[int] = []
    zm: List[int] = []
    st: List[int] = []
    cmds_checked: List[Dict[str, Any]] = []
    sw_3rt_ok = 0

    with tempfile.TemporaryDirectory(prefix="corvel_rtl_") as td_str:
        td = Path(td_str)
        for ci, cmd in enumerate(commands_raw):
            q = np.asarray(cmd["q"], dtype=np.int8)
            s = np.asarray(cmd["s"], dtype=np.uint8)
            z = np.asarray(cmd["z"], dtype=np.int8)
            x = np.asarray(cmd["x"], dtype=np.int8)
            gz = np.asarray(cmd["group_zero"], dtype=np.uint8)
            stall = int(bool(cmd.get("stall", False)))

            py_y = cv_gemv_ref_py(rows, groups, skip, q, s, z, x, gz)
            py_fnv = fnv64_i32(py_y)

            if run_3rt_sw:
                ftxt = td / f"cmd_{ci}.txt"
                write_fixture_txt(ftxt, rows, groups, skip, q, s, z, x, gz)
                c11_res = json.loads(subprocess.check_output([c11_bin, str(ftxt)], text=True))
                js_res = json.loads(subprocess.check_output(["node", js_bin, str(ftxt)], text=True))
                if (c11_res["status"] == 0 and js_res["status"] == 0
                        and c11_res["y_fnv64"] == js_res["y_fnv64"] == py_fnv
                        and c11_res["y"] == js_res["y"] == py_y):
                    sw_3rt_ok += 1

            for blk in range(blocks):
                for tile in range(tiles):
                    vals = [int(q[blk * p + r, tile * t + l]) for r in range(p) for l in range(t)]
                    wm.append(_packed(vals, 4))
                for g in range(groups):
                    mvals = [int(s[blk * p + r, g]) | ((int(z[blk * p + r, g]) & 15) << 8) for r in range(p)]
                    mm.append(_packed(mvals, 12))
            for tile in range(tiles):
                qm.append(_packed([int(x[tile * t + l]) for l in range(t)], 8))
            zm.append(sum(int(bool(gz[g])) << g for g in range(groups)))
            st.append(stall)

            cmds_checked.append({
                "groups": groups,
                "zero_groups": int(np.sum(gz != 0)),
                "stall": stall,
                "expected_y": py_y,
                "expected_fnv64": py_fnv,
            })

        _write_hex(td / "weights.hex", wm, p * t * 4)
        _write_hex(td / "meta.hex", mm, p * 12)
        _write_hex(td / "query.hex", qm, t * 8)
        _write_hex(td / "zero.hex", zm, groups)
        _write_hex(td / "stall.hex", st, 1)

        def make_tb(dut_inst: str, out_sv: Path) -> None:
            src = TB_TEMPLATE
            for k, v in (
                ("@ROWS@", str(rows)), ("@COLS@", str(cols)), ("@P@", str(p)), ("@T@", str(t)),
                ("@PAIR@", str(pair)), ("@SKIP@", str(skip)), ("@TELEM@", "1"), ("@CMDS@", str(len(commands_raw))),
                ("@DIR@", str(td)), ("@DUT_INST@", dut_inst),
            ):
                src = src.replace(k, v)
            out_sv.write_text(src, encoding="utf-8")

        # 1. Verilator 5.052 on raw SystemVerilog
        tb_v = td / "tb_verilator.sv"
        make_tb(DUT_PARAM_INST, tb_v)
        vdir = td / "obj_v"
        vcomp = subprocess.run(
            ["nice", "-n", "15", shutil.which("verilator") or "verilator", "--binary", "--build-jobs", "1", "-Wno-fatal", "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND",
             "-Wno-UNUSEDSIGNAL", "-Wno-UNUSEDPARAM", "--Mdir", str(vdir), str(rtl_path), str(tb_v)],
            capture_output=True, text=True,
        )
        if vcomp.returncode != 0:
            return {"pass": False, "verilator_ok": False, "error": f"VERILATOR_COMPILE:{vcomp.stderr[-300:]}"}
        # Find exact executable created by verilator (--binary creates V<top_or_first>)
        v_exes = [f for f in vdir.iterdir() if f.is_file() and f.name.startswith("V") and "." not in f.name]
        vrun = subprocess.run([str(v_exes[0])], capture_output=True, text=True)
        v_ok, v_msg, v_cmds = _parse_sim_log(vrun.stdout, rows, p, cmds_checked, skip, t, pair)

        # 2. Yosys flattened netlist -> Icarus Verilog 13.0 lockstep
        iv_ok: Optional[bool] = None
        iv_msg = "SKIPPED"
        iv_cmds: List[Dict[str, Any]] = []
        if run_icarus_yosys:
            net_v = td / "core_flat.v"
            ys = subprocess.run(
                ["yosys", "-q", "-p",
                 f'read_verilog -sv "{rtl_path}"; '
                 f'chparam -set ROWS {rows} -set COLS {cols} -set P {p} -set T {t} '
                 f'-set PAIR_REG {pair} -set SKIP_ZERO {skip} -set TELEMETRY 1 cv_gemv_core; '
                 f'hierarchy -check -top cv_gemv_core; proc; flatten; opt; check -assert; '
                 f'write_verilog -noattr "{net_v}";'],
                capture_output=True, text=True,
            )
            if ys.returncode != 0:
                iv_ok, iv_msg = False, f"YOSYS_ERR:{ys.stderr[-200:]}"
            else:
                tb_iv = td / "tb_icarus.sv"
                make_tb(DUT_NETLIST_INST, tb_iv)
                vvp = td / "sim.vvp"
                ic = subprocess.run(["iverilog", "-g2012", "-o", str(vvp), str(net_v), str(tb_iv)],
                                    capture_output=True, text=True)
                if ic.returncode != 0:
                    iv_ok, iv_msg = False, f"IV_COMPILE:{ic.stderr[-200:]}"
                else:
                    ir = subprocess.run(["vvp", str(vvp)], capture_output=True, text=True)
                    iv_ok, iv_msg, iv_cmds = _parse_sim_log(ir.stdout, rows, p, cmds_checked, skip, t, pair)

        lockstep_ok = (v_ok and (iv_ok is None or (iv_ok and v_cmds == iv_cmds)))
        sw_ok = (not run_3rt_sw) or (sw_3rt_ok == len(commands_raw))
        return {
            "pass": bool(lockstep_ok and sw_ok),
            "shape": {"rows": rows, "cols": cols, "p": p, "t": t, "pair_reg": pair, "skip_zero": skip},
            "commands": len(commands_raw),
            "total_outputs": rows * len(commands_raw),
            "sw_3rt_exact": sw_3rt_ok,
            "verilator_ok": v_ok,
            "verilator_msg": v_msg,
            "icarus_yosys_ok": iv_ok,
            "icarus_yosys_msg": iv_msg,
            "dual_sim_cycle_exact": (v_cmds == iv_cmds) if run_icarus_yosys else None,
            "per_cmd": v_cmds,
        }
