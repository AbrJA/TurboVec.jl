# TurboVec rows: build time, single-query latency, batch throughput,
# recall@k and exact persisted size for every bit width, calibrated or
# not.
#
#   julia --project=bench -t 4 bench/run_turbo.jl

include("common.jl")

b = load_benchmark()
io = open(tsv_path("turbo"), "w")
println(io, TSV_HEADER)

for bits in (4, 3, 2), calibrated in (false, true)
    idx = TurboQuantIndex(b.dim, bits)
    if calibrated
        calibrate!(idx, b.X[1:min(1000, b.n), :])
    end
    t_build = @elapsed add!(idx, b.X)

    _, slots = search(idx, b.Q, b.k)
    rec = recall_at_k(slots, b.truth)
    t_single = best_time(() -> search(idx, b.Q[1:1, :], b.k); reps = 20)
    t_batch = best_time(() -> search(idx, b.Q, b.k); reps = 5)

    write_row(io; library = "TurboVec",
              config = "$(bits)-bit $(calibrated ? "calibrated" : "raw")",
              build_s = t_build, query_ms = t_batch / b.nq * 1000, recall = rec,
              index_bytes = serialized_len(idx),
              note = @sprintf("single query %.2f ms", t_single * 1000))
end
close(io)
println("wrote ", tsv_path("turbo"))
