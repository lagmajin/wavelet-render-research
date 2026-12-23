# Small numeric helpers shared by the experiments (population variance,
# matching src/metrics.mjs).

function mean_value(x)
  s = 0.0
  for v in x
    s += v
  end
  s / length(x)
end

function variance_value(x)
  m = mean_value(x)
  s = 0.0
  for v in x
    s += (v - m)^2
  end
  s / length(x)
end

# Least-squares slope of log10(y) vs log10(x) for x, y > 0.
function log_log_slope(xs, ys)
  pts = [(x, y) for (x, y) in zip(xs, ys) if x > 0 && y > 0]
  length(pts) < 2 && return NaN
  lx = [log10(p[1]) for p in pts]
  ly = [log10(p[2]) for p in pts]
  mx = mean_value(lx)
  my = mean_value(ly)
  num = 0.0
  den = 0.0
  for i in eachindex(lx)
    num += (lx[i] - mx) * (ly[i] - my)
    den += (lx[i] - mx)^2
  end
  num / den
end
