using TurboVec, Random
const TV = TurboVec
function main()
    dim, bits, n = 768, 4, 100_000
    X = randn(MersenneTwister(1), Float32, n, dim)
    idx = TurboQuantIndex(dim, bits)
    add!(idx, X)
    q = X[1, :]
    qb = Vector{Float32}(undef, dim)
    sc = Vector{Float32}(undef, dim)
    prep = TV._prepare_lut(idx, q, qb, sc)
    tprep = @elapsed for _ in 1:20
        TV._prepare_lut(idx, q, qb, sc)
    end
    ctx = TV.ScanCtx(idx)
    out = Vector{Float32}(undef, 64)
    tscan = @elapsed for _ in 1:5
        h2 = TV.TopK(64)
        TV._scan_blocks!(h2, prep, ctx, 0, idx.n_blocks, nothing, out)
    end
    tfull = @elapsed for _ in 1:5
        search(idx, view(X, 1:1, :), 64)
    end
    println("prepare_lut: ", round(tprep / 20 * 1000, digits = 3), " ms/query")
    println("scan:        ", round(tscan / 5 * 1000, digits = 3), " ms/query")
    println("full search: ", round(tfull / 5 * 1000, digits = 3), " ms/query")

    # Steady-state allocations per batch size (dim 768, 4-bit, k = 64).
    println()
    println("batch allocations, dim=768 4-bit, k=64, threads=", Threads.nthreads(), ":")
    for nq in (1, 4, 8)
        Q = randn(MersenneTwister(10 + nq), Float32, nq, dim)
        search(idx, Q, 64)
        search(idx, Q, 64)
        bytes = @allocated search(idx, Q, 64)
        println("  nq=", nq, ": ", bytes, " B  (", round(Int, bytes / nq), " B/query)")
    end
end
main()
