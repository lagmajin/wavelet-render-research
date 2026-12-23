// Experiment F -- wavelets in 4D: a light field.
//
// A light field L(s,t,u,v) has two spatial and two angular coordinates. For a
// textured plane at constant depth, L is a sheared copy of the texture:
// L = T(s + a u, t + a v). The shear is not aligned with the wavelet axes, so
// the discontinuities of T become 3D hypersurfaces in 4D and the edge-counting
// argument predicts a much slower nonlinear approximation rate than in 2D:
//
//   error^2 ~ M^{-1/(d-1)}  =>  error ~ M^{-1/2} (d=2),  M^{-1/6} (d=4).
//
// A view-independent ("diffuse") light field L = g(s,t) only varies in 2
// dimensions and should compress like a 2D image: effective dimension matters,
// not the nominal one.

import { HAAR, dwt2, idwt2, rankDetails, composeKept, l2sq } from "../src/wavelets.mjs";
import { mwt4, imwt4 } from "../src/wavelets_nd.mjs";
import { mwtND, imwtND } from "../src/wavelets_nd.mjs";
import { sceneField } from "../src/fields.mjs";
import { eigenSym } from "../src/linalg.mjs";
import { logLogSlope } from "../src/metrics.mjs";

const KEEPS = [16, 64, 256, 1024, 4096, 16384, 65536];

const frac = (v) => v - Math.floor(v);

function curve2D(img, N, levels, keeps) {
  const coefs = dwt2(img, N, levels, HAAR.h);
  const ranked = rankDetails(coefs, N, levels);
  const energy = l2sq(img);
  return keeps.map((keep) => {
    const rec = idwt2(composeKept(coefs, N, levels, ranked, keep), N, levels, HAAR.h);
    let err2 = 0;
    for (let i = 0; i < img.length; i++) {
      const d = img[i] - rec[i];
      err2 += d * d;
    }
    return { keep, relError: Math.sqrt(err2 / energy) };
  });
}

function curve4D(data, dims, keeps) {
  const coefs = mwt4(data, dims, HAAR.h);
  const energy = l2sq(coefs);
  const ranked = [];
  for (let i = 1; i < coefs.length; i++) ranked.push({ i, v: Math.abs(coefs[i]) });
  ranked.sort((a, b) => b.v - a.v);
  return keeps.map((keep) => {
    const out = new Float64Array(coefs.length);
    out[0] = coefs[0];
    for (let j = 0; j < Math.min(keep, ranked.length); j++) out[ranked[j].i] = coefs[ranked[j].i];
    const rec = imwt4(out, dims, HAAR.h);
    let err2 = 0;
    for (let i = 0; i < data.length; i++) {
      const d = data[i] - rec[i];
      err2 += d * d;
    }
    return { keep, relError: Math.sqrt(err2 / energy) };
  });
}

function slopeOf(curve, lo = 256, hi = 16384) {
  const pts = curve.filter((p) => p.keep >= lo && p.keep <= hi);
  return logLogSlope(pts.map((p) => p.keep), pts.map((p) => p.relError));
}

export function runExpF({ dims = [32, 32, 16, 16], keeps = KEEPS, N2 = 256, levels2 = 6 } = {}) {  const [D0, D1, D2, D3] = dims;
  const total = D0 * D1 * D2 * D3;
  const lightfield = new Float64Array(total);
  const diffuse = new Float64Array(total);
  for (let i0 = 0; i0 < D0; i0++) {
    for (let i1 = 0; i1 < D1; i1++) {
      for (let i2 = 0; i2 < D2; i2++) {
        for (let i3 = 0; i3 < D3; i3++) {
          const s = (i0 + 0.5) / D0;
          const t = (i1 + 0.5) / D1;
          const u = (i2 + 0.5) / D2;
          const v = (i3 + 0.5) / D3;
          const idx = ((i0 * D1 + i1) * D2 + i2) * D3 + i3;
          lightfield[idx] = sceneField(frac(s + 0.5 * u), frac(t + 0.5 * v));
          diffuse[idx] = sceneField(s, t);
        }
      }
    }
  }

  const img2 = new Float64Array(N2 * N2);
  for (let r = 0; r < N2; r++) {
    for (let c = 0; c < N2; c++) img2[r * N2 + c] = sceneField((c + 0.5) / N2, (r + 0.5) / N2);
  }

  const curves = {
    image2d: curve2D(img2, N2, levels2, keeps),
    lightfield4d: curve4D(lightfield, dims, keeps),
    diffuse4d: curve4D(diffuse, dims, keeps),
  };
  const slopes = Object.fromEntries(Object.entries(curves).map(([k, v]) => [k, slopeOf(v)]));

  return { dims, keeps, N2, levels2, curves, slopes };
}

// Shear-aligned (disparity-compensated) light field: L_b(s,t,u,v) =
// L(s - b u, t - b v, u, v). With the true disparity b = a the field becomes
// view-independent, T(s,t), and compresses like a 2D image.
export function runExpFShear({ dims = [32, 32, 16, 16], keeps = KEEPS, shears = [0, 0.25, 0.5, 0.75], disparity = 0.5 } = {}) {
  const [D0, D1, D2, D3] = dims;
  const total = D0 * D1 * D2 * D3;
  const rows = [];
  for (const shear of shears) {
    const data = new Float64Array(total);
    for (let i0 = 0; i0 < D0; i0++) {
      for (let i1 = 0; i1 < D1; i1++) {
        for (let i2 = 0; i2 < D2; i2++) {
          for (let i3 = 0; i3 < D3; i3++) {
            const s = (i0 + 0.5) / D0;
            const t = (i1 + 0.5) / D1;
            const u = (i2 + 0.5) / D2;
            const v = (i3 + 0.5) / D3;
            const idx = ((i0 * D1 + i1) * D2 + i2) * D3 + i3;
            data[idx] = sceneField(frac(s + (disparity - shear) * u), frac(t + (disparity - shear) * v));
          }
        }
      }
    }
    const curve = curve4D(data, dims, keeps);
    rows.push({ shear, curve, slope: slopeOf(curve) });
  }
  return { dims, keeps, rows };
}

// Angular rank of the light field: at every spatial point the 16x16 angular
// slice is a matrix; its effective rank (singular values above tol * max) is
// 1 for a view-independent field and high when parallax mixes views.
export function runExpFAngularRank({ dims = [32, 32, 16, 16], shears = [0, 0.5], tol = 0.01, disparity = 0.5 } = {}) {
  const [D0, D1, D2, D3] = dims;
  const rows = [];
  for (const shear of shears) {
    const ranks = [];
    for (let i0 = 0; i0 < D0; i0++) {
      for (let i1 = 0; i1 < D1; i1++) {
        // angular slice A[u][v]
        const A = Array.from({ length: D2 }, () => new Float64Array(D3));
        for (let i2 = 0; i2 < D2; i2++) {
          for (let i3 = 0; i3 < D3; i3++) {
            const s = (i0 + 0.5) / D0;
            const t = (i1 + 0.5) / D1;
            const u = (i2 + 0.5) / D2;
            const v = (i3 + 0.5) / D3;
            A[i2][i3] = sceneField(frac(s + (disparity - shear) * u), frac(t + (disparity - shear) * v));
          }
        }
        // singular values of the D2 x D3 matrix via the Gram of the smaller side
        const G = Array.from({ length: D3 }, () => new Float64Array(D3));
        for (let i = 0; i < D3; i++) {
          for (let j = i; j < D3; j++) {
            let s2 = 0;
            for (let k = 0; k < D2; k++) s2 += A[k][i] * A[k][j];
            G[i][j] = s2;
            G[j][i] = s2;
          }
        }
        const { values } = eigenSym(G);
        const sig = values.map((v) => Math.sqrt(Math.max(0, v)));
        const smax = Math.max(...sig);
        ranks.push(smax > 0 ? sig.filter((v) => v > tol * smax).length : 0);
      }
    }
    rows.push({ shear, meanRank: ranks.reduce((a, b) => a + b, 0) / ranks.length, maxRank: Math.max(...ranks), angularSize: D3 });
  }
  return { dims, tol, rows };
}

// Occluded light field: a front object (texture at disparity aF, opaque inside
// a disk in its own coordinates) over a background texture at disparity aB.
// With occlusion the field mixes two disparities and has a 4D occlusion
// boundary, so the M-term exponent is compared with each single layer.
export function runExpFOccluded({
  dims = [32, 32, 16, 16],
  keeps = KEEPS,
  layers = [
    { front: 0.25, back: 0.75 },
    { front: 0.5, back: 0.2 },
  ],
  radius = 0.25,
} = {}) {
  const [D0, D1, D2, D3] = dims;
  const total = D0 * D1 * D2 * D3;
  const rows = [];
  const build = (fn) => {
    const data = new Float64Array(total);
    for (let i0 = 0; i0 < D0; i0++) {
      for (let i1 = 0; i1 < D1; i1++) {
        for (let i2 = 0; i2 < D2; i2++) {
          for (let i3 = 0; i3 < D3; i3++) {
            const s = (i0 + 0.5) / D0;
            const t = (i1 + 0.5) / D1;
            const u = (i2 + 0.5) / D2;
            const v = (i3 + 0.5) / D3;
            data[((i0 * D1 + i1) * D2 + i2) * D3 + i3] = fn(s, t, u, v);
          }
        }
      }
    }
    const curve = curve4D(data, dims, keeps);
    return { curve, slope: slopeOf(curve) };
  };

  for (const { front, back } of layers) {
    const frontOnly = build((s, t, u, v) => sceneField(frac(s + front * u), frac(t + front * v)));
    const backOnly = build((s, t, u, v) => sceneField(frac(s + back * u), frac(t + back * v)));
    const occluded = build((s, t, u, v) => {
      const xf = frac(s + front * u);
      const yf = frac(t + front * v);
      if (Math.hypot(xf - 0.5, yf - 0.5) < radius) return sceneField(xf, yf);
      return sceneField(frac(s + back * u), frac(t + back * v));
    });
    rows.push({
      front,
      back,
      frontSlope: frontOnly.slope,
      backSlope: backOnly.slope,
      occludedSlope: occluded.slope,
      occludedCurve: occluded.curve,
      frontCurve: frontOnly.curve,
      backCurve: backOnly.curve,
    });
  }
  return { dims, keeps, radius, rows };
}

// Layered light field: layers are composited front to back; each layer is a
// disk in its own (disparity-sheared) coordinates, the last one is the
// background. Measures how the M-term exponent degrades with the number of
// disparity layers and occlusion boundaries.
export function runExpFMultilayer({
  dims = [32, 32, 16, 16],
  keeps = KEEPS,
  configs = [
    { name: "1 layer", layers: [{ disparity: 0.75, radius: 2 }] },
    {
      name: "2 layers",
      layers: [
        { disparity: 0.25, radius: 0.18 },
        { disparity: 0.75, radius: 2 },
      ],
    },
    {
      name: "3 layers",
      layers: [
        { disparity: 0.25, radius: 0.18 },
        { disparity: 0.5, radius: 0.3 },
        { disparity: 0.75, radius: 2 },
      ],
    },
    {
      name: "4 layers",
      layers: [
        { disparity: 0.15, radius: 0.14 },
        { disparity: 0.35, radius: 0.22 },
        { disparity: 0.55, radius: 0.3 },
        { disparity: 0.75, radius: 2 },
      ],
    },
  ],
} = {}) {
  const [D0, D1, D2, D3] = dims;
  const total = D0 * D1 * D2 * D3;
  const rows = [];
  for (const cfg of configs) {
    const data = new Float64Array(total);
    for (let i0 = 0; i0 < D0; i0++) {
      for (let i1 = 0; i1 < D1; i1++) {
        for (let i2 = 0; i2 < D2; i2++) {
          for (let i3 = 0; i3 < D3; i3++) {
            const s = (i0 + 0.5) / D0;
            const t = (i1 + 0.5) / D1;
            const u = (i2 + 0.5) / D2;
            const v = (i3 + 0.5) / D3;
            let value = 0;
            for (const layer of cfg.layers) {
              const x = frac(s + layer.disparity * u);
              const y = frac(t + layer.disparity * v);
              if (Math.hypot(x - 0.5, y - 0.5) < layer.radius) {
                value = sceneField(x, y);
                break;
              }
            }
            data[((i0 * D1 + i1) * D2 + i2) * D3 + i3] = value;
          }
        }
      }
    }
    const curve = curve4D(data, dims, keeps);
    rows.push({ name: cfg.name, layers: cfg.layers.length, curve, slope: slopeOf(curve) });
  }
  return { dims, keeps, rows };
}

// Layer-wise disparity alignment: the occluded light field
//   L = alpha * F + (1 - alpha) * B
// with F and B each shear-aligned to their own disparity (so both are
// view-independent) and alpha the binary occlusion mask. Each component is
// wavelet coded with its share of the total budget and compared with the plain
// M-term approximation of L at the same budget.
export function runExpFLayerWise({
  dims = [32, 32, 16, 16],
  keeps = [256, 1024, 4096],
  front = 0.25,
  back = 0.75,
  radius = 0.25,
  splits = [0.8, 0.9, 0.95],
} = {}) {
  const [D0, D1, D2, D3] = dims;
  const total = D0 * D1 * D2 * D3;
  const F = new Float64Array(total);
  const Bv = new Float64Array(total);
  const AL = new Float64Array(total);
  const LF = new Float64Array(total);
  for (let i0 = 0; i0 < D0; i0++) {
    for (let i1 = 0; i1 < D1; i1++) {
      for (let i2 = 0; i2 < D2; i2++) {
        for (let i3 = 0; i3 < D3; i3++) {
          const s = (i0 + 0.5) / D0;
          const t = (i1 + 0.5) / D1;
          const u = (i2 + 0.5) / D2;
          const v = (i3 + 0.5) / D3;
          const xf = frac(s + front * u);
          const yf = frac(t + front * v);
          const xb = frac(s + back * u);
          const yb = frac(t + back * v);
          const a = Math.hypot(xf - 0.5, yf - 0.5) < radius ? 1 : 0;
          const idx = ((i0 * D1 + i1) * D2 + i2) * D3 + i3;
          F[idx] = sceneField(xf, yf);
          Bv[idx] = sceneField(xb, yb);
          AL[idx] = a;
          LF[idx] = a ? F[idx] : Bv[idx];
        }
      }
    }
  }

  const transform = (x) => mwtND(x, dims, HAAR.h);
  const cF = transform(F);
  const cB = transform(Bv);
  const cA = transform(AL);
  const cL = transform(LF);
  const rank = (c) => [...c.keys()].filter((i) => i !== 0).sort((a, b) => Math.abs(c[b]) - Math.abs(c[a]));
  const rF = rank(cF);
  const rB = rank(cB);
  const rA = rank(cA);
  const rL = rank(cL);
  const keepRecon = (c, order, M) => {
    const out = new Float64Array(c.length);
    out[0] = c[0];
    for (let k = 0; k < Math.min(M, order.length); k++) out[order[k]] = c[order[k]];
    return imwtND(out, dims, HAAR.h);
  };
  const relErr = (rec) => {
    let e = 0;
    let r2 = 0;
    for (let i = 0; i < rec.length; i++) {
      e += (rec[i] - LF[i]) ** 2;
      r2 += LF[i] * LF[i];
    }
    return Math.sqrt(e / r2);
  };

  const rows = [];
  for (const M of keeps) {
    const plain = relErr(keepRecon(cL, rL, M));
    let best = { error: Infinity, split: 0 };
    for (const split of splits) {
      const Ma = Math.round(split * M);
      const Ml = Math.round((M - Ma) / 2);
      const ah = keepRecon(cA, rA, Ma);
      const fh = keepRecon(cF, rF, Ml);
      const bh = keepRecon(cB, rB, Ml);
      const rec = new Float64Array(total);
      for (let i = 0; i < total; i++) rec[i] = ah[i] * fh[i] + (1 - ah[i]) * bh[i];
      const err = relErr(rec);
      if (err < best.error) best = { error: err, split };
    }
    rows.push({ budget: M, plain, layered: best.error, split: best.split, gain: plain / best.error });
  }
  return { dims, keeps, front, back, radius, rows };
}
