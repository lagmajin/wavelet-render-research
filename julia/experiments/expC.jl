# Experiment C in Julia -- multiresolution control variates.
# Mirrors experiments/expC_control_variate.mjs.

const DENSE = 512

function dense_stats(field, levels)
  vals = [field((c - 0.5) / DENSE, (r - 0.5) / DENSE) for r in 1:DENSE, c in 1:DENSE]
  vf = variance_value(vals)
  out = Dict{Int, NamedTuple}()
  for level in levels
    B = 1 << level
    bs = DENSE ÷ B
    blockMean = zeros(B * B)
    muG = 0.0
    for br in 0:B-1, bc in 0:B-1
      s = 0.0
      for r in 0:bs-1, c in 0:bs-1
        s += vals[br*bs+r+1, bc*bs+c+1]
      end
      m = s / (bs * bs)
      blockMean[br*B+bc+1] = m
      muG += m / (B * B)
    end
    vg = 0.0
    for m in blockMean
      vg += (m - muG)^2
    end
    vg /= length(blockMean)
    out[level] = (rho2=vg / vf, muG=muG, blockMean=blockMean, B=B)
  end
  out
end

function run_exp_c(; N=4096, N0=1024, seeds=300, levels=[1, 2, 3, 4, 5], fieldName="scene")
  field = field_by_name(fieldName)
  dense = dense_stats(field, levels)
  plain = Float64[]
  cvExact = Dict(l => Float64[] for l in levels)
  cvEstimated = Dict(l => Float64[] for l in levels)

  for s in 0:seeds-1
    rng = Mulberry32(9000 + s)
    total = N0 + N
    vals = zeros(total)
    px = zeros(total)
    py = zeros(total)
    for i in 1:total
      px[i] = rng()
      py[i] = rng()
      vals[i] = field(px[i], py[i])
    end
    push!(plain, mean_value(vals))

    for level in levels
      B = 1 << level
      bin = i -> floor(Int, py[i] * B) * B + floor(Int, px[i] * B) + 1

      # (1) Exact control: g and mu_g known, residual over the last N samples.
      muG = dense[level].muG
      blockMean = dense[level].blockMean
      resExact = 0.0
      for i in N0+1:total
        resExact += vals[i] - blockMean[bin(i)]
      end
      push!(cvExact[level], muG + resExact / N)

      # (2) Estimated control: block means from the first N0 samples.
      sums0 = zeros(B * B)
      counts0 = zeros(Int, B * B)
      for i in 1:N0
        bi = bin(i)
        sums0[bi] += vals[i]
        counts0[bi] += 1
      end
      overall0 = mean_value(view(vals, 1:N0))
      bm0 = zeros(B * B)
      for i in eachindex(bm0)
        bm0[i] = counts0[i] > 0 ? sums0[i] / counts0[i] : overall0
      end
      muGHat = 0.0
      for m in bm0
        muGHat += m / length(bm0)
      end
      resPaid = 0.0
      for i in N0+1:total
        resPaid += vals[i] - bm0[bin(i)]
      end
      push!(cvEstimated[level], muGHat + resPaid / N)
    end
  end

  varPlain = variance_value(plain)
  varRatioExact = Dict(l => variance_value(cvExact[l]) / varPlain for l in levels)
  varRatioEstimated = Dict(l => variance_value(cvEstimated[l]) / varPlain for l in levels)
  rho2Exact = Dict(l => dense[l].rho2 for l in levels)

  (field=fieldName, N=N, N0=N0, seeds=seeds, levels=levels, varPlain=varPlain,
    varRatioExact=varRatioExact, varRatioEstimated=varRatioEstimated, rho2Exact=rho2Exact)
end
