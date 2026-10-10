# Generate the shared corpus and exact ground truth.
#
#   julia --project=bench bench/prep_data.jl
#
# Sizes can be overridden with TV_BENCH_N, TV_BENCH_DIM, TV_BENCH_NQ and
# TV_BENCH_K (defaults: 50 000 × 128, 200 queries, k = 10).

include("common.jl")

n = parse(Int, get(ENV, "TV_BENCH_N", "50000"))
dim = parse(Int, get(ENV, "TV_BENCH_DIM", "128"))
nq = parse(Int, get(ENV, "TV_BENCH_NQ", "200"))
k = parse(Int, get(ENV, "TV_BENCH_K", "10"))
nt = parse(Int, get(ENV, "TV_BENCH_NT", "64"))   # held-out tuning queries

mkpath(DATA_DIR)
X = gen_corpus(n, dim, 0x9E3779B97F4A7C15)
Q = gen_corpus(nq, dim, 0xC2B2AE3D27D4EB4F)
Qt = gen_corpus(nt, dim, 0x165667B19E3779F9)
truth = brute_topk(X, Q, k)

save_rowmajor(joinpath(DATA_DIR, "corpus.f32"), X)
save_rowmajor(joinpath(DATA_DIR, "queries.f32"), Q)
save_rowmajor(joinpath(DATA_DIR, "tune.f32"), Qt)
save_truth(joinpath(DATA_DIR, "truth.i64"), truth)
write(joinpath(DATA_DIR, "meta.txt"), "$n $dim $nq $k $nt\n")
println("wrote $n × $dim corpus, $nq queries (+$nt tuning), k=$k to $DATA_DIR")
