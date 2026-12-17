#!/usr/bin/env node
/**
 * Independent ES2022 JavaScript reference oracle for Corvel CV-GEMV W4A8-G32 integer contract.
 * Uses BigInt exact int64 accumulation + single final int32 saturation matching SPEC.md & core_r16.sv.
 */
import fs from "node:fs";
import { pathToFileURL } from "node:url";

const INT32_MIN = -2147483648n;
const INT32_MAX = 2147483647n;

function sat32(v) {
  if (v > INT32_MAX) return 2147483647;
  if (v < INT32_MIN) return -2147483648;
  return Number(v);
}

function fnv64I32(vals) {
  let h = 0xcbf29ce484222325n;
  const prime = 0x100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (let i = 0; i < vals.length; i++) {
    const u = vals[i] >>> 0;
    for (let b = 0; b < 4; b++) {
      h = ((h ^ BigInt((u >>> (b * 8)) & 0xff)) * prime) & mask;
    }
  }
  return h.toString(16).padStart(16, "0");
}

export function evalFixtureText(text) {
  const toks = text.trim().split(/\s+/);
  let p = 0;
  const rows = Number(toks[p++]);
  const groups = Number(toks[p++]);
  const skipZero = Number(toks[p++]) !== 0;
  const cols = groups * 32;

  const gz = new Uint8Array(groups);
  for (let g = 0; g < groups; g++) gz[g] = Number(toks[p++]) ? 1 : 0;
  const x = new Int32Array(cols);
  for (let c = 0; c < cols; c++) x[c] = Number(toks[p++]);

  const y = new Array(rows);
  for (let r = 0; r < rows; r++) {
    const s = new Int32Array(groups);
    const z = new Int32Array(groups);
    const q = new Int32Array(cols);
    for (let g = 0; g < groups; g++) s[g] = Number(toks[p++]);
    for (let g = 0; g < groups; g++) z[g] = Number(toks[p++]);
    for (let c = 0; c < cols; c++) q[c] = Number(toks[p++]);

    let rowAcc = 0n;
    for (let g = 0; g < groups; g++) {
      if (z[g] < -8 || z[g] > 7) return { status: 3, rows, groups, y_fnv64: null, y: [] };
      if (skipZero && gz[g]) continue;
      let gsum = 0n;
      const baseC = g * 32;
      const zv = BigInt(z[g]);
      for (let k = 0; k < 32; k++) {
        const qv = q[baseC + k];
        if (qv < -8 || qv > 7) return { status: 3, rows, groups, y_fnv64: null, y: [] };
        gsum += (BigInt(qv) - zv) * BigInt(x[baseC + k]);
      }
      rowAcc += BigInt(s[g]) * gsum;
    }
    y[r] = sat32(rowAcc);
  }
  return { status: 0, rows, groups, y_fnv64: fnv64I32(y), y };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const path = process.argv[2];
  if (!path) {
    console.error("Usage: cv_gemv_ref.mjs <fixture.txt>");
    process.exit(2);
  }
  const res = evalFixtureText(fs.readFileSync(path, "utf-8"));
  console.log(JSON.stringify(res));
}
