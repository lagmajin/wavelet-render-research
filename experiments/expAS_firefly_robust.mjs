// Experiment AS -- Monte-Carlo fireflies and robust estimators.
//
// Path-tracer pixel estimates are means of radiance samples; rare very bright
// paths (specular/light "fireflies") make the sample mean unbiased but
// extremely high variance at practical sample counts. Production denoisers
// and clamp/trim filters trade a little bias for much lower variance. This is
// a self-contained deterministic statistical study with an EXACT mixture mean
// (no external renderer): with probability p a sample is a bright firefly F,
// otherwise it is a base Uniform[0,1] radiance. At N samples/pixel over many
// independent trials we compare the mean, median, symmetric trimmed mean and
// fixed-threshold clamped means, reporting mean estimate, bias, variance and
// RMSE against the exact distribution mean. Read-only, no file writes.
//
// Reproduce:
//   node experiments/expAS_firefly_robust.mjs
// Captured output: results/firefly_robust.txt

import { mulberry32 } from "../src/rng.mjs";

const f3 = (v) => Number(v).toFixed(3);
const f4 = (v) => Number(v).toFixed(4);

function mean(a) {
  let s = 0;
  for (const v of a) s += v;
  return s / a.length;
}

export function runExpAS({ N = 32, T = 20000, p = 0.02, F = 40, seed = 20261230 } = {}) {
  // Base Y ~ Uniform[0,1] has mean 0.5; firefly value F with prob p.
  const mu = (1 - p) * 0.5 + p * F;
  const rng = mulberry32(seed);
  const kTrim = Math.floor(0.1 * N);

  const names = ["mean", "median", "trim10", "clamp5", "clamp20"];
  const acc = {};
  for (const k of names) acc[k] = { sum: 0, sqErr: 0 };

  for (let t = 0; t < T; t++) {
    const x = new Array(N);
    for (let i = 0; i < N; i++) {
      const u = rng();
      x[i] = u < p ? F : rng();
    }
    const sorted = x.slice().sort((a, b) => a - b);

    const vals = {
      mean: mean(x),
      median: N % 2 ? sorted[(N - 1) / 2] : 0.5 * (sorted[N / 2 - 1] + sorted[N / 2]),
      trim10: mean(sorted.slice(kTrim, N - kTrim)),
      clamp5: mean(x.map((v) => (v > 5 ? 5 : v))),
      clamp20: mean(x.map((v) => (v > 20 ? 20 : v))),
    };

    for (const k of names) {
      const e = vals[k];
      acc[k].sum += e;
      const d = e - mu;
      acc[k].sqErr += d * d;
    }
  }

  const rows = names.map((k) => {
    const meanEst = acc[k].sum / T;
    const mse = acc[k].sqErr / T;
    const bias = meanEst - mu;
    const variance = Math.max(0, mse - bias * bias);
    return { estimator: k, meanEst, bias, variance, rmse: Math.sqrt(mse) };
  });

  return { N, T, p, F, baseMean: 0.5, mu, fireflyProbPerPixel: 1 - Math.pow(1 - p, N), rows };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  const r = runExpAS();
  console.log("$ node experiments/expAS_firefly_robust.mjs   (deterministic heavy-tail MC estimator study)");
  console.log(`# Mixture: firefly value ${r.F} with prob p=${r.p}, else base Uniform[0,1] (mean 0.5); N=${r.N} samples/pixel, T=${r.T} trials.`);
  console.log(`# Exact distribution mean mu = (1-p)*0.5 + p*F = ${f4(r.mu)}; P(>=1 firefly in N) = ${f3(r.fireflyProbPerPixel)} (rare-event dominated).`);
  console.log("# meanEst over trials; bias=meanEst-mu; variance of estimator; RMSE=sqrt(bias^2+variance).");
  console.log("estimator meanEst bias variance RMSE");
  for (const x of r.rows) {
    console.log(`${x.estimator} mean=${f4(x.meanEst)} bias=${f4(x.bias)} var=${f4(x.variance)} rmse=${f4(x.rmse)}`);
  }
  console.log("# expAS done. The sample mean is unbiased but rare fireflies dominate its variance; median/trim/clamp lower RMSE by trading bias. Clamp threshold controls the bias-variance tradeoff (clamp20 preserves more firefly energy, clamp5 suppresses more).");
}
