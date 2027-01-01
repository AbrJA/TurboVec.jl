# Inference and allocation guardrails for the public entry points.
# Allocation ceilings are deliberately generous (about 5-10x measured
# steady state) so they catch structural regressions rather than GC
# or platform noise.

@testset "type stability" begin
    rng = MersenneTwister(0x75AB)
    dim, bits, n = 64, 4, 128
    X = rand_rows(rng, n, dim)
    Q = rand_rows(rng, 4, dim)
    q = X[1, :]
    ids = UInt64.(1:n)

    idx = TurboQuantIndex(dim, bits)
    @inferred TurboQuantIndex(dim, bits)
    @inferred TurboQuantIndex(bits)
    @inferred add!(idx, X)
    @inferred add!(idx, q)
    @inferred add!(idx, Float64.(X[1:1, :]))
    @inferred search(idx, Q, 5)
    @inferred search(idx, Q, 5; mask = trues(length(idx)))
    @inferred search(idx, q, 5)
    @inferred search(idx, Q, 5; staged = true)
    @inferred search(idx, Float64.(Q), 5)
    @inferred scales(idx)
    @inferred tqplus_shift(idx)
    @inferred tqplus_scale(idx)
    @inferred calibration_state(idx)
    @inferred is_calibrated(idx)
    @inferred blocked_codes(idx)
    @inferred packed_codes(idx)
    @inferred from_parts(dim, bits, length(idx), packed_codes(idx), scales(idx))
    @inferred serialized_len(idx)
    @inferred to_bytes(idx)
    @inferred from_bytes(TurboQuantIndex, to_bytes(idx))
    @inferred swap_remove!(idx, 1)
    @inferred codebook(bits, dim)
    @inferred single_query_parallelizes(n)
    @inferred single_query_parallelizes_masked(n)
    @inferred single_query_parallelizes_masked(n, trues(n))
    @inferred validation_parallelizes(n)
    @inferred TurboVec._staged_applies(4, 40_000, 5)

    cidx = TurboQuantIndex(dim, 2)
    @inferred calibrate!(cidx, X)
    @inferred add!(cidx, X)
    @inferred search(cidx, Q, 5)

    m = IdMapIndex(dim, bits)
    @inferred IdMapIndex(dim, bits)
    @inferred IdMapIndex(bits)
    @inferred add_with_ids!(m, X, ids)
    @inferred search(m, Q, 5)
    @inferred search(m, Q, 5; allowlist = ids[1:3])
    @inferred search(m, q, 5)
    @inferred contains_id(m, ids[1])
    @inferred haskey(m, ids[1])
    @inferred is_addable(m, UInt64[10_000])
    @inferred remove!(m, ids[1])
    @inferred external_ids(m)
    @inferred scales(m)
    @inferred tqplus_shift(m)
    @inferred tqplus_scale(m)
    @inferred calibration_state(m)
    @inferred is_calibrated(m)
    @inferred keys(m)
end

@testset "batch workspace buffers" begin
    ws = TurboVec.LutWorkspace(64, 4)
    ng = TurboVec.n_byte_groups(64, 4)
    @test length(ws.tableA) == 32 * ng
    @test length(ws.tableB) == 32 * ng
    if TurboVec.HAS_AVX512BW
        @test length(ws.tableC) == 32 * ng
        @test length(ws.tableD) == 32 * ng
        @test length(ws.outC) == 64 && length(ws.outD) == 64
    else
        @test isempty(ws.tableC) && isempty(ws.tableD)
        @test isempty(ws.outC) && isempty(ws.outD)
    end
end

@testset "allocation ceilings" begin
    rng = MersenneTwister(0x75AC)
    dim = 64
    X = rand_rows(rng, 256, dim)
    Q4 = rand_rows(rng, 4, dim)
    q = X[1, :]

    # warm every path: compilation is not what is measured
    for _ in 1:2
        add!(TurboQuantIndex(dim, 4), X)
    end
    idx = TurboQuantIndex(dim, 4)
    add!(idx, X)
    for _ in 1:2
        search(idx, q, 10)
        search(idx, Q4, 10)
    end

    @test (@allocated search(idx, q, 10)) < 100_000
    @test (@allocated search(idx, Q4, 10)) < 300_000
    @test (@allocated add!(TurboQuantIndex(dim, 4), X)) < 200_000
    @test (@allocated packed_codes(idx)) < 100_000
    @test (@allocated to_bytes(idx)) < 200_000

    # Batch search reuses per-worker LUT scratch: an 8-query batch at
    # dim 768 costs far less than 8 independent per-query LUT builds
    # (which measured ~610 KB before the workspace).
    rng2 = MersenneTwister(0x75AD)
    big = TurboQuantIndex(768, 4)
    add!(big, rand_rows(rng2, 256, 768))
    Q8 = rand_rows(rng2, 8, 768)
    search(big, Q8, 10)
    search(big, Q8, 10)
    @test (@allocated search(big, Q8, 10)) < 300_000
end
