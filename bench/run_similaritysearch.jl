# SimilaritySearch.jl rows: SearchGraph (a navigable proximity graph in
# the HNSW family) built with library defaults, queried at several beam
# sizes so the recall/latency trade-off is visible.
#
#   julia --project=bench -t 4 bench/run_similaritysearch.jl

include("common.jl")

import SimilaritySearch
const Dist = SimilaritySearch.Dist

b = load_benchmark()
io = open(tsv_path("similaritysearch"), "w")
println(io, TSV_HEADER)

Xdb = SimilaritySearch.MatrixDatabase(permutedims(b.X))  # dim × n columns
Qdb = SimilaritySearch.MatrixDatabase(permutedims(b.Q))
G = SimilaritySearch.SearchGraph(Dist.NormCosine(), Xdb)
ctx = SimilaritySearch.SearchGraphContext(; verbose = false)
t_build = @elapsed SimilaritySearch.index!(G, ctx)

for bsize in (4, 16, 64, 256)
    G.algo[] = SimilaritySearch.BeamSearch(bsize, 1.0, 1_000_000)
    knns, _ = SimilaritySearch.searchbatch(G, ctx, Qdb, b.k)
    ids = Int.(knns)
    minimum(ids) == 0 && (ids .+= 1)          # 1-based corpus ids
    rec = recall_at_k(permutedims(ids), b.truth)
    t = best_time(() -> SimilaritySearch.searchbatch(G, ctx, Qdb, b.k); reps = 5)
    write_row(io; library = "SimilaritySearch",
              config = "SearchGraph bsize=$bsize", build_s = t_build,
              query_ms = t / b.nq * 1000, recall = rec,
              index_bytes = Base.summarysize(G),
              note = "NormCosine, default build")
end

# Tuned against a held-out query set, then measured on the benchmark
# queries, so the recall is not self-scored.
if b.Qt !== nothing
    Qtdb = SimilaritySearch.MatrixDatabase(permutedims(b.Qt))
    t_tune = @elapsed SimilaritySearch.optimize_index!(G, ctx,
                                                       SimilaritySearch.MinRecall(0.9);
                                                       queries = Qtdb, ksearch = b.k,
                                                       numqueries = size(b.Qt, 1))
    knns, _ = SimilaritySearch.searchbatch(G, ctx, Qdb, b.k)
    ids = Int.(knns)
    minimum(ids) == 0 && (ids .+= 1)
    rec = recall_at_k(permutedims(ids), b.truth)
    t = best_time(() -> SimilaritySearch.searchbatch(G, ctx, Qdb, b.k); reps = 5)
    write_row(io; library = "SimilaritySearch",
              config = "SearchGraph tuned MinRecall(0.9)",
              build_s = t_build + t_tune, query_ms = t / b.nq * 1000, recall = rec,
              index_bytes = Base.summarysize(G),
              note = @sprintf("tuned %.1f s, bsize=%d", t_tune, G.algo[].bsize))
end
close(io)
println("wrote ", tsv_path("similaritysearch"))
