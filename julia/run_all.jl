# Julia port of the full experiment pipeline.
# Run from anywhere:  julia julia/run_all.jl
# Writes TSV tables under julia/results/, comparable with the Node outputs
# in results/ via julia/compare.mjs.

const ROOT = @__DIR__

include(joinpath(ROOT, "src", "rng.jl"))
include(joinpath(ROOT, "src", "metrics.jl"))
include(joinpath(ROOT, "src", "fields.jl"))
include(joinpath(ROOT, "src", "wavelets.jl"))
include(joinpath(ROOT, "experiments", "expA.jl"))
include(joinpath(ROOT, "experiments", "expB.jl"))
include(joinpath(ROOT, "experiments", "expC.jl"))

const OUT = joinpath(ROOT, "results")
mkpath(OUT)

t0 = time()
println("exp A: nonlinear approximation ...")
A = run_exp_a()
println("exp B: adaptive sampling ...")
B = run_exp_b()
println("exp C: control variates ...")
C = run_exp_c()

open(joinpath(OUT, "expA.tsv"), "w") do io
  println(io, "field\tbank\tkeep\trelError")
  for r in A.rows
    println(io, r.field, '\t', r.bank, '\t', r.keep, '\t', r.relError)
  end
end

open(joinpath(OUT, "expA_slopes.tsv"), "w") do io
  println(io, "key\tslope")
  for k in sort(collect(keys(A.slopes)))
    println(io, k, '\t', A.slopes[k])
  end
end

open(joinpath(OUT, "expB.tsv"), "w") do io
  println(io, "field\tbudget\tadaptiveMean\tadaptiveStd\tuniformPixel\tuniformBest\tuniformBestLevel")
  for b in B, i in eachindex(b.budgets)
    println(io, b.field, '\t', b.budgets[i], '\t', b.adaptive[i].mean, '\t', b.adaptive[i].std, '\t',
      b.uniformPixel[i], '\t', b.uniformBest[i], '\t', b.uniformBestLevel[i])
  end
end

open(joinpath(OUT, "expC.tsv"), "w") do io
  println(io, "level\trho2\tvarRatioExact\tvarRatioEstimated")
  for l in C.levels
    println(io, l, '\t', C.rho2Exact[l], '\t', C.varRatioExact[l], '\t', C.varRatioEstimated[l])
  end
end

println("wrote TSV tables to ", OUT)
println("elapsed ", round(time() - t0; digits=1), " s")
