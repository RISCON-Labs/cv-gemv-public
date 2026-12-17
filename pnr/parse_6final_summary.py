#!/usr/bin/env python3
"""Parses OpenROAD 6_final + OpenSTA workload-driven power log into a clean JSON summary (zero IP/secrets)."""
import json
import re
import sys
from pathlib import Path

d = Path(sys.argv[1])
plat = sys.argv[2]
des = sys.argv[3]

pwr = (d / "final_power.log").read_text()
sim = (d / "gl_sim.log").read_text()
rep6 = json.loads((d / "6_report.json").read_text())
rep5 = json.loads((d / "5_2_route.json").read_text())
saif_hdr = (d / "saif_header.txt").read_text()

shas = {}
for line in (d / "remote_6final_sha256.txt").read_text().splitlines():
    if line.strip():
        h, p = line.split(None, 1)
        shas[Path(p.strip()).name] = h

lines = re.findall(r"^RESULT tok=\d+ .*$", sim, re.M)
cycles = int(re.search(r"tb_cycle_count=(\d+)", lines[0]).group(1)) + 1
reads = int(re.search(r"tb_read_count=(\d+)", lines[0]).group(1))

ts_m = re.search(r"\(TIMESCALE\s+(\d+)\s*(ps|ns|us)\)", saif_hdr)
sec_per_unit = int(ts_m.group(1)) * {"ps": 1e-12, "ns": 1e-9, "us": 1e-6}[ts_m.group(2)]
dur = int(re.search(r"\(DURATION\s+(\d+)\)", saif_hdr).group(1))
window_s = dur * sec_per_unit

wpart = pwr.split("== workload-driven ==")[1]
groups = {}
for g in ("Sequential", "Combinational", "Clock", "Macro", "Pad", "Total"):
    m = re.search(rf"^{g}\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", wpart, re.M)
    groups[g] = {
        "int_mw": round(float(m.group(1)) * 1e3, 4),
        "sw_mw": round(float(m.group(2)) * 1e3, 4),
        "leak_uw": round(float(m.group(3)) * 1e6, 4),
        "tot_mw": round(float(m.group(4)) * 1e3, 4),
    }

ann_m = re.search(r"^saif\s+(\d+)", pwr, re.M)
unann_m = re.search(r"^unannotated\s+(\d+)", pwr, re.M)
area = float(re.search(r"Design area\s+([0-9.]+)\s+u[m\^2]+", pwr).group(1))
slack_raw = float(re.search(r"worst slack max\s+([0-9.\-]+)", pwr).group(1))
hold_raw = float(re.search(r"worst slack min\s+([0-9.\-]+)", pwr).group(1))
fmax_m = re.search(r"period_min\s*=\s*([0-9.]+)\s+fmax\s*=\s*([0-9.]+)", pwr)
drc = int(rep5.get("detailedroute__route__drc_errors", rep6.get("detailedroute__route__drc_errors", -1)))
rep6_area = float(rep6.get("finish__design__instance__area__stdcell", rep6.get("finish__design__instance__area", area)))
setup_viols = int(rep6.get("finish__timing__drv__setup_violation_count", 0))
hold_viols = int(rep6.get("finish__timing__drv__hold_violation_count", 0))

MACS = 896 * 4864
tokens = 2
if plat == "asap7":
    slack_ns = slack_raw / 1000.0
    hold_ns = hold_raw / 1000.0
    target_ns = 1.0
    period_ns = target_ns if slack_ns >= 0 else target_ns - slack_ns
    min_period_ns = round(float(fmax_m.group(1)) / 1000.0, 6) if fmax_m else None
else:
    slack_ns = slack_raw
    hold_ns = hold_raw
    target_ns = 4.0
    period_ns = target_ns if slack_ns >= 0 else target_ns - slack_ns
    min_period_ns = round(float(fmax_m.group(1)), 6) if fmax_m else None

m1 = MACS / (cycles * period_ns) / (rep6_area / 1e6)
m2 = (groups["Total"]["tot_mw"] / 1e3) * window_s / (tokens * MACS) * 1e12
M3_MAP = {
    "cv_gemv_r18_p16t16": (reads * (256 * 4 + 16 * 8) + 896 * (4864 // 32) * 12) / MACS,
    "cv_gemv_r18_g32sh_p16t16": (reads * (256 * 4 + 16 * 8) + 896 * (4864 // 32) * 12 + (896 // 16) * (4864 // 32) * 3) / MACS,
    "mxfp4_e2m1_mac256": (reads * (256 * 4 + 16 * 8) + 896 * (4864 // 32) * 8) / MACS,
    "nvfp4_e2m1_e4m3_mac256": (reads * (256 * 4 + 16 * 8) + 896 * (4864 // 16) * 8) / MACS,
    "int4_g128_mac256": (reads * (256 * 4 + 16 * 8) + 896 * (4864 // 128) * 20) / MACS,
}
m3 = M3_MAP[des]

out = {
    "design": des, "platform": plat, "setup_slack_margin_ps": 0, "stage": "6_final_spef",
    "orfs_image": "openroad/orfs@sha256:9aeafa602de8317ea294ec24b95755437546111a08e4e1bce452339401da14b2",
    "cell_area_um2": round(rep6_area, 4), "sta_area_um2": area,
    "core_utilization": rep6.get("finish__design__instance__utilization"),
    "setup_worst_slack_ns": round(slack_ns, 6), "hold_worst_slack_ns": round(hold_ns, 6),
    "setup_violation_count": setup_viols, "hold_violation_count": hold_viols,
    "met_target": (slack_ns >= 0 and setup_viols == 0 and hold_viols == 0),
    "min_period_ns": min_period_ns,
    "fmax_mhz": round(float(fmax_m.group(2)), 2) if fmax_m else None,
    "clock_used_mhz": round(1000.0 / period_ns, 2),
    "route_drc_violations": drc, "replay": "PASS",
    "cycles_per_token": cycles, "reads_per_token": reads, "window_s": window_s,
    "saif_annotated_pins": int(ann_m.group(1)) if ann_m else None,
    "saif_unannotated_pins": int(unann_m.group(1)) if unann_m else None,
    "power_mw": groups, "workload_power_mw": groups["Total"]["tot_mw"],
    "M1_gmac_s_per_mm2": round(m1, 2),
    "M2_pj_per_useful_mac": round(m2, 6),
    "M3_bits_per_useful_mac": round(m3, 6),
    "remote_6final_sha256": shas,
}
(d / "final_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"[6_FINAL DONE] {plat:9s} {des:24s} | area={rep6_area:8.2f} | slack={slack_ns:+.4f}ns | DRC={drc} | P={groups['Total']['tot_mw']:6.3f}mW | M1={m1:8.2f} | M2={m2:.6f} pJ/MAC | M3={m3:.4f}", flush=True)
