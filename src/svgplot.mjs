// Zero-dependency SVG line-chart helper, enough for the experiment figures.

const PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563", "#be123c"];

const esc = (s) =>
  String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

function niceTicks(min, max, count = 5) {
  if (!(max > min)) return [min];
  const range = max - min;
  const raw = range / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm >= 5 ? 5 : norm >= 2 ? 2 : 1) * mag;
  const ticks = [];
  for (let t = Math.ceil(min / step) * step; t <= max + step * 1e-9; t += step) ticks.push(t);
  return ticks;
}

function logTicks(min, max) {
  const eMin = Math.ceil(Math.log10(min));
  const eMax = Math.floor(Math.log10(max));
  // Guard against absurd spans (e.g. denormal values near underflow).
  if (eMax - eMin > 20) {
    const ticks = [];
    const lmin = Math.log10(min);
    const lmax = Math.log10(max);
    for (let i = 0; i <= 5; i++) ticks.push(10 ** (lmin + ((lmax - lmin) * i) / 5));
    return ticks;
  }
  const ticks = [];
  for (let e = eMin; e <= eMax; e++) {
    ticks.push(10 ** e);
  }
  if (ticks.length < 2) {
    // fall back to a couple of interior ticks for narrow ranges
    const lmin = Math.log10(min);
    const lmax = Math.log10(max);
    const mid = (lmin + lmax) / 2;
    ticks.length = 0;
    ticks.push(10 ** lmin, 10 ** mid, 10 ** lmax);
  }
  return ticks;
}

function fmt(v) {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e4 || a < 1e-3) {
    const e = Math.floor(Math.log10(a));
    const m = v / 10 ** e;
    return `${Number(m.toFixed(2))}e${e}`;
  }
  return `${Number(v.toFixed(3))}`;
}

export function lineChart({
  title = "",
  xLabel = "",
  yLabel = "",
  series = [],
  width = 760,
  height = 460,
  logX = false,
  logY = false,
  xDomain = null,
  yDomain = null,
}) {
  const ml = 78;
  const mr = 190;
  const mt = 46;
  const mb = 58;
  const pw = width - ml - mr;
  const ph = height - mt - mb;

  const xsAll = [];
  const ysAll = [];
  for (const s of series) {
    for (let i = 0; i < s.points.length; i++) {
      xsAll.push(s.points[i][0]);
      ysAll.push(s.points[i][1]);
      if (s.err) {
        ysAll.push(s.points[i][1] - s.err[i]);
        ysAll.push(s.points[i][1] + s.err[i]);
      }
    }
  }
  let x0 = xDomain ? xDomain[0] : Math.min(...xsAll);
  let x1 = xDomain ? xDomain[1] : Math.max(...xsAll);
  let y0 = yDomain ? yDomain[0] : Math.min(...ysAll);
  let y1 = yDomain ? yDomain[1] : Math.max(...ysAll);

  const tx = (v) => {
    const t = logX ? Math.log10(Math.max(v, Number.MIN_VALUE)) : v;
    const a = logX ? Math.log10(Math.max(x0, Number.MIN_VALUE)) : x0;
    const b = logX ? Math.log10(Math.max(x1, Number.MIN_VALUE)) : x1;
    return ml + ((t - a) / (b - a || 1)) * pw;
  };
  const ty = (v) => {
    const t = logY ? Math.log10(Math.max(v, Number.MIN_VALUE)) : v;
    const a = logY ? Math.log10(Math.max(y0, Number.MIN_VALUE)) : y0;
    const b = logY ? Math.log10(Math.max(y1, Number.MIN_VALUE)) : y1;
    return mt + ph - ((t - a) / (b - a || 1)) * ph;
  };

  const xTicks = logX ? logTicks(x0, x1) : niceTicks(x0, x1);
  const yTicks = logY ? logTicks(y0, y1) : niceTicks(y0, y1);

  const parts = [];
  parts.push(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" font-family="Segoe UI, Helvetica, Arial, sans-serif">`,
  );
  parts.push(`<rect width="${width}" height="${height}" fill="#ffffff"/>`);
  if (title) {
    parts.push(
      `<text x="${ml + pw / 2}" y="24" text-anchor="middle" font-size="15" font-weight="600" fill="#111827">${esc(title)}</text>`,
    );
  }

  // Grid + ticks.
  for (const t of xTicks) {
    const X = tx(t);
    if (X < ml - 1 || X > ml + pw + 1) continue;
    parts.push(`<line x1="${X}" y1="${mt}" x2="${X}" y2="${mt + ph}" stroke="#e5e7eb" stroke-width="1"/>`);
    parts.push(
      `<text x="${X}" y="${mt + ph + 20}" text-anchor="middle" font-size="11" fill="#4b5563">${fmt(t)}</text>`,
    );
  }
  for (const t of yTicks) {
    const Y = ty(t);
    if (Y < mt - 1 || Y > mt + ph + 1) continue;
    parts.push(`<line x1="${ml}" y1="${Y}" x2="${ml + pw}" y2="${Y}" stroke="#e5e7eb" stroke-width="1"/>`);
    parts.push(
      `<text x="${ml - 10}" y="${Y + 4}" text-anchor="end" font-size="11" fill="#4b5563">${fmt(t)}</text>`,
    );
  }
  parts.push(
    `<rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="none" stroke="#9ca3af" stroke-width="1"/>`,
  );

  // Series.
  series.forEach((s, si) => {
    const color = s.color || PALETTE[si % PALETTE.length];
    const dash = s.dash ? ` stroke-dasharray="${s.dash}"` : "";
    if (s.err) {
      for (let i = 0; i < s.points.length; i++) {
        const [x, y] = s.points[i];
        const e = s.err[i];
        if (!(e > 0)) continue;
        parts.push(
          `<line x1="${tx(x)}" y1="${ty(y - e)}" x2="${tx(x)}" y2="${ty(y + e)}" stroke="${color}" stroke-width="1.2" opacity="0.55"/>`,
        );
        parts.push(
          `<line x1="${tx(x) - 3}" y1="${ty(y - e)}" x2="${tx(x) + 3}" y2="${ty(y - e)}" stroke="${color}" stroke-width="1.2" opacity="0.55"/>`,
        );
        parts.push(
          `<line x1="${tx(x) - 3}" y1="${ty(y + e)}" x2="${tx(x) + 3}" y2="${ty(y + e)}" stroke="${color}" stroke-width="1.2" opacity="0.55"/>`,
        );
      }
    }
    const d = s.points.map(([x, y], i) => `${i === 0 ? "M" : "L"}${tx(x).toFixed(2)},${ty(y).toFixed(2)}`).join(" ");
    parts.push(`<path d="${d}" fill="none" stroke="${color}" stroke-width="2"${dash}/>`);
    for (const [x, y] of s.points) {
      parts.push(`<circle cx="${tx(x)}" cy="${ty(y)}" r="2.8" fill="${color}"/>`);
    }
  });

  // Axis labels.
  if (xLabel) {
    parts.push(
      `<text x="${ml + pw / 2}" y="${height - 14}" text-anchor="middle" font-size="12" fill="#374151">${esc(xLabel)}</text>`,
    );
  }
  if (yLabel) {
    parts.push(
      `<text transform="translate(20 ${mt + ph / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="#374151">${esc(yLabel)}</text>`,
    );
  }

  // Legend.
  series.forEach((s, si) => {
    const color = s.color || PALETTE[si % PALETTE.length];
    const y = mt + 14 + si * 20;
    parts.push(`<line x1="${ml + pw + 18}" y1="${y}" x2="${ml + pw + 42}" y2="${y}" stroke="${color}" stroke-width="2.5"/>`);
    parts.push(`<text x="${ml + pw + 48}" y="${y + 4}" font-size="11" fill="#374151">${esc(s.name)}</text>`);
  });

  parts.push("</svg>");
  return parts.join("\n");
}
