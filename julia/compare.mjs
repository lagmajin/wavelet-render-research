// Compare the Julia port (julia/results/*.tsv) against the Node reference
// outputs (results/*.json). Usage: node julia/compare.mjs
import { readFileSync } from "node:fs";

const HERE = new URL(".", import.meta.url);
const JULIA_OUT = new URL("results/", HERE);
const NODE_OUT = new URL("../results/", HERE);

const readJson = (name) => JSON.parse(readFileSync(new URL(name, NODE_OUT), "utf8"));
const readTsv = (name) => {
  const lines = readFileSync(new URL(name, JULIA_OUT), "utf8").trim().split(/\r?\n/);
  const header = lines[0].split("\t");
  return lines.slice(1).map((line) => {
    const cells = line.split("\t");
    const row = {};
    header.forEach((h, i) => (row[h] = cells[i]));
    return row;
  });
};

let mismatches = 0;
let worst = 0;
const worstBy = {};

function cmp(group, label, js, jl, tol = 1e-9) {
  const a = Number(js);
  const b = Number(jl);
  const rel = Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b), 1e-12);
  if (!(rel <= tol)) {
    mismatches++;
    console.log(`MISMATCH ${group} ${label}: node=${a} julia=${b} rel=${rel.toExponential(2)}`);
  }
  if (rel > worst) worst = rel;
  worstBy[group] = Math.max(worstBy[group] ?? 0, rel);
}

function cmpInt(group, label, js, jl) {
  if (Number(js) !== Number(jl)) {
    mismatches++;
    console.log(`MISMATCH ${group} ${label}: node=${js} julia=${jl}`);
  }
}

// ---------------------------------------------------------------- experiment A
{
  const A = readJson("expA.json");
  const rows = readTsv("expA.tsv");
  const slopes = new Map(readTsv("expA_slopes.tsv").map((r) => [r.key, r.slope]));
  const byKey = new Map(rows.map((r) => [`${r.field}/${r.bank}/${r.keep}`, r.relError]));
  let n = 0;
  for (const r of A.rows) {
    cmp("A relError", `${r.field}/${r.bank}/M=${r.keep}`, r.relError, byKey.get(`${r.field}/${r.bank}/${r.keep}`));
    n++;
  }
  for (const [k, v] of Object.entries(A.slopes)) cmp("A slope", k, v, slopes.get(k));
  console.log(`A: compared ${n} error values and ${Object.keys(A.slopes).length} slopes`);
}

// ---------------------------------------------------------------- experiment B
{
  const B = readJson("expB.json");
  const rows = readTsv("expB.tsv");
  const byKey = new Map(rows.map((r) => [`${r.field}/${r.budget}`, r]));
  let n = 0;
  for (const b of B) {
    b.budgets.forEach((budget, i) => {
      const j = byKey.get(`${b.field}/${budget}`);
      const label = `${b.field}/N=${budget}`;
      cmp("B adaptive mean", label, b.adaptive[i].mean, j.adaptiveMean);
      cmp("B adaptive std", label, b.adaptive[i].std, j.adaptiveStd);
      cmp("B uniform pixel", label, b.uniformPixel[i], j.uniformPixel);
      cmp("B uniform best", label, b.uniformBest[i], j.uniformBest);
      cmpInt("B best level", label, b.uniformBestLevel[i], j.uniformBestLevel);
      n++;
    });
  }
  console.log(`B: compared ${n} budget rows (5 metrics each)`);
}

// ---------------------------------------------------------------- experiment C
{
  const C = readJson("expC.json");
  const rows = readTsv("expC.tsv");
  const byLevel = new Map(rows.map((r) => [Number(r.level), r]));
  for (const l of C.levels) {
    const j = byLevel.get(l);
    cmp("C rho2", `j=${l}`, C.rho2Exact[l], j.rho2);
    cmp("C exact", `j=${l}`, C.varRatioExact[l], j.varRatioExact);
    cmp("C estimated", `j=${l}`, C.varRatioEstimated[l], j.varRatioEstimated);
  }
  console.log(`C: compared ${C.levels.length} levels (3 metrics each)`);
}

console.log("\nmax relative difference by group:");
for (const [k, v] of Object.entries(worstBy)) console.log(`  ${k.padEnd(18)} ${v.toExponential(2)}`);
console.log(`overall max relative difference: ${worst.toExponential(2)}`);
if (mismatches > 0) {
  console.log(`\n${mismatches} mismatch(es)`);
  process.exit(1);
}
console.log("\nJulia port matches the Node reference within 1e-9 relative tolerance.");
