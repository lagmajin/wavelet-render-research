# Orthogonal wavelet filter banks and separable 2D transforms, matching
# src/wavelets.mjs. Periodic boundary handling on the torus.

const HAAR_H = [sqrt(0.5), sqrt(0.5)]

const SQRT3 = sqrt(3.0)
const D4_H = [
  (1 + SQRT3) / (4 * sqrt(2.0)),
  (3 + SQRT3) / (4 * sqrt(2.0)),
  (3 - SQRT3) / (4 * sqrt(2.0)),
  (1 - SQRT3) / (4 * sqrt(2.0)),
]

# Ordered registry.
const BANKS = [("haar", HAAR_H), ("d4", D4_H)]

# Quadrature-mirror high-pass: g[k] = (-1)^k h[L-1-k] (0-based k).
function high_pass(h)
  L = length(h)
  [iseven(k) ? h[L-k] : -h[L-k] for k in 0:L-1]
end

# One analysis step on a periodic 1D signal of even length.
function dwt1(x, h)
  N = length(x)
  L = length(h)
  g = high_pass(h)
  half = N >> 1
  a = zeros(half)
  d = zeros(half)
  for n in 0:half-1
    sa = 0.0
    sd = 0.0
    for k in 0:L-1
      xi = x[mod(2n + k, N)+1]
      sa += h[k+1] * xi
      sd += g[k+1] * xi
    end
    a[n+1] = sa
    d[n+1] = sd
  end
  (a, d)
end

# One synthesis step (inverse of dwt1 for an orthonormal bank).
function idwt1(a, d, h)
  half = length(a)
  N = half << 1
  L = length(h)
  g = high_pass(h)
  x = zeros(N)
  for n in 0:half-1
    for k in 0:L-1
      m = mod(2n + k, N) + 1
      x[m] += h[k+1] * a[n+1] + g[k+1] * d[n+1]
    end
  end
  x
end

# In-place separable 2D forward transform of an N x N image.
function dwt2(img, N, levels, h)
  out = copy(img)
  tmp = zeros(N)
  for lev in 0:levels-1
    M = N >> lev
    half = M >> 1
    # Rows.
    for r in 1:M
      tmp[1:M] .= view(out, r, 1:M)
      a, d = dwt1(tmp[1:M], h)
      out[r, 1:half] .= a
      out[r, half+1:M] .= d
    end
    # Columns.
    for c in 1:M
      tmp[1:M] .= view(out, 1:M, c)
      a, d = dwt1(tmp[1:M], h)
      out[1:half, c] .= a
      out[half+1:M, c] .= d
    end
  end
  out
end

# Inverse of dwt2.
function idwt2(coefs, N, levels, h)
  out = copy(coefs)
  tmp = zeros(N)
  for lev in levels-1:-1:0
    M = N >> lev
    half = M >> 1
    # Columns.
    for c in 1:M
      tmp[1:M] .= view(out, 1:M, c)
      x = idwt1(tmp[1:half], tmp[half+1:M], h)
      out[1:M, c] .= x
    end
    # Rows.
    for r in 1:M
      tmp[1:M] .= view(out, r, 1:M)
      x = idwt1(tmp[1:half], tmp[half+1:M], h)
      out[r, 1:M] .= x
    end
  end
  out
end

# Mask of the approximation block at the coarsest level (size K x K).
function approx_mask(N, levels)
  K = N >> levels
  mask = falses(N, N)
  mask[1:K, 1:K] .= true
  mask
end

# Detail coefficients ranked by decreasing magnitude.
function rank_details(coefs, N, levels)
  mask = approx_mask(N, levels)
  cand = Tuple{Float64, Int, Int}[]
  for r in 1:N, c in 1:N
    if !mask[r, c]
      push!(cand, (abs(coefs[r, c]), r, c))
    end
  end
  sort!(cand; by=first, rev=true)
  cand
end

# Approximation block plus the `keep` largest ranked details.
function compose_kept(coefs, N, levels, ranked, keep)
  mask = approx_mask(N, levels)
  out = zeros(N, N)
  out[mask] .= coefs[mask]
  for j in 1:min(keep, length(ranked))
    _, r, c = ranked[j]
    out[r, c] = coefs[r, c]
  end
  out
end

l2sq(x) = sum(abs2, x)
