# Experiment A in Julia -- nonlinear wavelet approximation.
# Mirrors experiments/expA_nonlinear_approximation.mjs.

const KEEP_LIST = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]

function run_exp_a(; N = 256, levels = 6)
  rows = NamedTuple[]
  for (fname, field) in FIELDS
    img = [field((c - 0.5) / N, (r - 0.5) / N) for r in 1:N, c in 1:N]
    energy = l2sq(img)
    for (bname, h) in BANKS
      coefs = dwt2(img, N, levels, h)
      ranked = rank_details(coefs, N, levels)
      for keep in KEEP_LIST
        rec = idwt2(compose_kept(coefs, N, levels, ranked, keep), N, levels, h)
        err2 = 0.0
        for r in 1:N, c in 1:N
          d = img[r, c] - rec[r, c]
          err2 += d * d
        end
        push!(rows, (field=fname, bank=bname, keep=keep, relError=sqrt(err2 / energy)))
      end
    end
  end
  slopes = Dict{String, Float64}()
  for (fname, _) in FIELDS, (bname, _) in BANKS
    pts = [r for r in rows if r.field == fname && r.bank == bname && 64 <= r.keep <= 8192]
    slopes["$fname/$bname"] = log_log_slope([p.keep for p in pts], [p.relError for p in pts])
  end
  (N=N, levels=levels, keepList=KEEP_LIST, rows=rows, slopes=slopes)
end
