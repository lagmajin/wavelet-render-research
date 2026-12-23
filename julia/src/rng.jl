# Deterministic PRNG (mulberry32), matching src/rng.mjs bit for bit so that
# the Julia and Node experiments draw identical samples.

mutable struct Mulberry32
  s::UInt32
end

Mulberry32(seed::Integer) = Mulberry32(UInt32(seed))

function (r::Mulberry32)()::Float64
  r.s += 0x6d2b79f5
  t = r.s
  t = (t ⊻ (t >> 15)) * (t | 0x00000001)
  t = t ⊻ (t + (t ⊻ (t >> 7)) * (t | 0x0000003d))
  Float64(t ⊻ (t >> 14)) / 4294967296.0
end
