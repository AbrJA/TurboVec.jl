# NearestNeighborDescent.jl rows: approximate kNN graph construction on
# the corpus plus its search entry point for the held-out queries.
#
# NNDescent is a graph-construction algorithm first; its external-query
# search is a secondary feature and is weak on this data, so both the
# default and a tuned run are reported.
#
#   julia --project=bench -t 4 bench/run_nndescent.jl

include("common.jl")

import NearestNeighborDescent as NND
using Distances: CosineDist

b = load_benchmark()
io = open(tsv_path("nndescent"), "w")
println(io, TSV_HEADER)

data = [b.X[i, :] for i in 1:b.n]
queries = [b.Q[i, :] for i in 1:b.nq]

function query_rows!(graph; config, build_s, max_candidates)
    indices, _ = NND.search(graph, queries, b.k; max_candidates = max_candidates)
    ids = Int.(indices)
    minimum(ids) == 0 && (ids .+= 1)
    rec = recall_at_k(permutedims(ids), b.truth)
    t = best_time(() -> NND.search(graph, queries, b.k; max_candidates = max_candidates);
                  reps = 5)
    write_row(io; library = "NearestNeighborDescent", config = config,
              build_s = build_s, query_ms = t / b.nq * 1000, recall = rec,
              index_bytes = Base.summarysize(graph),
              note = "CosineDist, max_candidates=$max_candidates")
end

# warm up/compile on a small slice
NND.nndescent(data[1:min(200, b.n)], min(b.k, 100), CosineDist())

t_default = @elapsed g_default = NND.nndescent(data, b.k, CosineDist())
query_rows!(g_default; config = "k=$(b.k) default", build_s = t_default,
            max_candidates = 20)

t_tuned = @elapsed g_tuned = NND.nndescent(data, b.k, CosineDist();
                                           max_iters = 30, precision = 1e-6)
query_rows!(g_tuned; config = "k=$(b.k) tuned", build_s = t_tuned,
            max_candidates = 100)

close(io)
println("wrote ", tsv_path("nndescent"))
