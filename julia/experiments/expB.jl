# Experiment B in Julia -- adaptive Haar sampling on a quadtree.
# Mirrors experiments/expB_adaptive_sampling.mjs.

const GRID = 128
const PIXEL_LEVEL = 7
const BASE_LEVEL = 3
const INIT_SAMPLES = 8
const SPLIT_SAMPLES = 8
const GT_N = 512
const BUDGETS = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
const SEEDS = 5

mutable struct Block
  level::Int
  ox::Int
  oy::Int
  sx::Vector{Float64}
  sy::Vector{Float64}
  sv::Vector{Float64}
end

Block(level, ox, oy) = Block(level, ox, oy, Float64[], Float64[], Float64[])

block_size(b::Block) = 1 << (PIXEL_LEVEL - b.level)
block_area(b::Block) = (block_size(b) / GRID)^2

function block_mean(b::Block)
  n = length(b.sv)
  n == 0 && return 0.5
  s = 0.0
  for v in b.sv
    s += v
  end
  s / n
end

function block_sample_var(b::Block)
  n = length(b.sv)
  n < 2 && return 0.0
  m = block_mean(b)
  s = 0.0
  for v in b.sv
    s += (v - m)^2
  end
  s / (n - 1)
end

function fill_leaves(leaves)
  img = zeros(GRID, GRID)
  for b in leaves
    s = block_size(b)
    img[b.oy+1:b.oy+s, b.ox+1:b.ox+s] .= block_mean(b)
  end
  img
end

function mse_gt(img, gt)
  f = GT_N ÷ GRID
  s = 0.0
  for r in 1:GT_N, c in 1:GT_N
    d = gt[r, c] - img[(r - 1) ÷ f + 1, (c - 1) ÷ f + 1]
    s += d * d
  end
  s / (GT_N * GT_N)
end

function ground_truth(field)
  [field((c - 0.5) / GT_N, (r - 0.5) / GT_N) for r in 1:GT_N, c in 1:GT_N]
end

function draw_block!(b::Block, n::Int, field, rng, spent)
  s = block_size(b)
  for _ in 1:n
    x = (b.ox + rng() * s) / GRID
    y = (b.oy + rng() * s) / GRID
    push!(b.sx, x)
    push!(b.sy, y)
    push!(b.sv, field(x, y))
  end
  spent[] += n
  nothing
end

function split_block!(leaves, b::Block, field, rng, spent, splitSamples)
  half = block_size(b) ÷ 2
  children = Block[]
  for dr in 0:1, dc in 0:1
    push!(children, Block(b.level + 1, b.ox + dc * half, b.oy + dr * half))
  end
  for i in eachindex(b.sv)
    ci = ((b.sy[i] >= b.oy + half) ? 2 : 0) + ((b.sx[i] >= b.ox + half) ? 1 : 0) + 1
    push!(children[ci].sx, b.sx[i])
    push!(children[ci].sy, b.sy[i])
    push!(children[ci].sv, b.sv[i])
  end
  empty!(b.sx)
  empty!(b.sy)
  empty!(b.sv)
  for ch in children
    draw_block!(ch, splitSamples, field, rng, spent)
  end
  i = findfirst(x -> x === b, leaves)
  splice!(leaves, i, children)
  nothing
end

function adaptive_render(field, budget, seed;
    baseLevel=BASE_LEVEL, initSamples=INIT_SAMPLES,
    splitSamples=SPLIT_SAMPLES, minSamplesToSplit=8)
  rng = Mulberry32(seed)
  spent = Ref(0)
  leaves = Block[]
  B0 = 1 << baseLevel
  rootSize = GRID >> baseLevel
  initN = max(2, min(initSamples, fld(budget, B0 * B0)))
  for r in 0:B0-1, c in 0:B0-1
    b = Block(baseLevel, c * rootSize, r * rootSize)
    draw_block!(b, initN, field, rng, spent)
    push!(leaves, b)
  end

  while true
    best = nothing
    bestScore = 0.0
    for b in leaves
      (b.level >= PIXEL_LEVEL || length(b.sv) < minSamplesToSplit) && continue
      score = block_area(b) * block_sample_var(b)
      if score > bestScore
        bestScore = score
        best = b
      end
    end
    if best === nothing || spent[] + 4 * splitSamples > budget
      break
    end
    split_block!(leaves, best, field, rng, spent, splitSamples)
  end

  remaining = budget - spent[]
  if remaining > 0
    weights = [sqrt(block_area(b) * max(block_sample_var(b), 1e-12)) for b in leaves]
    total = sum(weights)
    counts = [floor(Int, remaining * w / total) for w in weights]
    rem = remaining - sum(counts)
    order = sortperm(weights, rev=true)
    k = 1
    while rem > 0
      counts[order[k]] += 1
      rem -= 1
      k = k % length(order) + 1
    end
    for (i, b) in enumerate(leaves)
      counts[i] > 0 && draw_block!(b, counts[i], field, rng, spent)
    end
  end

  (img=fill_leaves(leaves), leaves=length(leaves), spent=spent[])
end

function uniform_render(field, budget, seed, level)
  rng = Mulberry32(seed * 1000 + level)
  B = 1 << level
  bs = GRID ÷ B
  counts = fill(fld(budget, B * B), B * B)
  rem = budget - counts[1] * (B * B)
  while rem > 0
    counts[floor(Int, rng() * length(counts))+1] += 1
    rem -= 1
  end
  sums = zeros(B * B)
  total = 0.0
  for r in 1:B, c in 1:B
    idx = (r - 1) * B + c
    s = 0.0
    for _ in 1:counts[idx]
      x = ((c - 1) * bs + rng() * bs) / GRID
      y = ((r - 1) * bs + rng() * bs) / GRID
      s += field(x, y)
    end
    sums[idx] = s
    total += s
  end
  globalMean = total / budget
  img = zeros(GRID, GRID)
  for r in 1:B, c in 1:B
    idx = (r - 1) * B + c
    m = counts[idx] > 0 ? sums[idx] / counts[idx] : globalMean
    img[(r-1)*bs+1:r*bs, (c-1)*bs+1:c*bs] .= m
  end
  img
end

function std_value(x)
  m = mean_value(x)
  sqrt(sum((v - m)^2 for v in x) / max(1, length(x) - 1))
end

function run_exp_b(; seeds=SEEDS, budgets=BUDGETS, fieldNames=["scene", "smooth"])
  out = NamedTuple[]
  for fname in fieldNames
    field = field_by_name(fname)
    gt = ground_truth(field)
    adaptive = NamedTuple[]
    uniformPixel = Float64[]
    uniformBest = Float64[]
    uniformBestLevel = Int[]
    for budget in budgets
      errs = [sqrt(mse_gt(adaptive_render(field, budget, 100 + s).img, gt)) for s in 0:seeds-1]
      push!(adaptive, (mean=mean_value(errs), std=std_value(errs)))

      pixErrs = [sqrt(mse_gt(uniform_render(field, budget, 7 + s, PIXEL_LEVEL), gt)) for s in 0:seeds-1]
      push!(uniformPixel, mean_value(pixErrs))

      bestErr = Inf
      bestLevel = -1
      for level in BASE_LEVEL:PIXEL_LEVEL
        4^level > budget && continue
        e = [sqrt(mse_gt(uniform_render(field, budget, 7 + s, level), gt)) for s in 0:seeds-1]
        m = mean_value(e)
        if m < bestErr
          bestErr = m
          bestLevel = level
        end
      end
      push!(uniformBest, bestErr)
      push!(uniformBestLevel, bestLevel)
    end
    push!(out, (field=fname, budgets=budgets, seeds=seeds, adaptive=adaptive,
      uniformPixel=uniformPixel, uniformBest=uniformBest, uniformBestLevel=uniformBestLevel))
  end
  out
end
