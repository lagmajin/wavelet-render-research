# Synthetic radiance fields on the torus [0,1)^2, matching src/fields.mjs.

const TAU = 2 * π

clamp01(v) = v < 0 ? 0.0 : (v > 1 ? 1.0 : v)

# Smooth, band-limited-ish illumination: no discontinuities.
function smooth_field(x, y)
  v = 0.10
  v += 0.55 * exp(-((x - 0.30)^2 + (y - 0.34)^2) / (2 * 0.07 * 0.07))
  v += 0.38 * exp(-((x - 0.72)^2 + (y - 0.62)^2) / (2 * 0.05 * 0.05))
  v += 0.22 * exp(-((x - 0.52)^2 + (y - 0.18)^2) / (2 * 0.10 * 0.10))
  v += 0.10 * sin(TAU * x) * cos(TAU * y)
  clamp01(v)
end

# A "scene": smooth illumination, a wavy shadow edge, a textured sphere with
# a sharp silhouette, a glossy ring and a thin bright line.
function scene_field(x, y)
  v = 0.14 + 0.30 * exp(-((x - 0.30)^2 + (y - 0.30)^2) / 0.06)

  # Sharp wavy occluder edge (step discontinuity).
  if y > 0.56 + 0.06 * sin(TAU * (2 * x + 0.15))
    v += 0.22
  end

  # Textured sphere with a sharp silhouette.
  dx = x - 0.63
  dy = y - 0.47
  r = hypot(dx, dy)
  if r < 0.19
    checker = (floor(Int, x / 0.05) + floor(Int, y / 0.05)) & 1
    v = checker == 1 ? 0.86 : 0.34
    v *= 0.75 + 0.25 * sqrt(max(0.0, 1 - (r / 0.19)^2))
  end

  # Glossy ring around the sphere.
  v += 0.25 * exp(-((r - 0.205)^2) / 0.0006)

  # Thin bright line.
  line = abs(y - (0.18 + 0.04 * sin(TAU * 3 * x)))
  v += 0.18 * exp(-(line^2) / 0.00008)

  clamp01(v)
end

# Worst case: discontinuities everywhere. Rotated, non-dyadic period.
function checker_field(x, y)
  ca = cos(0.4)
  sa = sin(0.4)
  u = x * ca + y * sa
  v = -x * sa + y * ca
  c = (floor(Int, u / 0.09) + floor(Int, v / 0.09)) & 1
  c == 1 ? 0.9 : 0.15
end

# Ordered registry (order matters for reports).
const FIELDS = [
  ("scene", scene_field),
  ("smooth", smooth_field),
  ("checker", checker_field),
]

field_by_name(name) = FIELDS[findfirst(p -> p[1] == name, FIELDS)][2]
