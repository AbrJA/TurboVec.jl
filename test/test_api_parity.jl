# Public-surface parity with turbovec: the accessors, constants and
# IO-generic entry points added on top of the core API.

@testset "api parity surface" begin
    rng = MersenneTwister(0xABC)
    dim, bits, n = 48, 4, 60
    X = rand_rows(rng, n, dim)
    idx = TurboQuantIndex(dim, bits)
    add!(idx, X)

    @testset "blocked_codes" begin
        cbs = blocked_codes(idx)
        @test cbs == idx.codes
        @test length(cbs) == TurboVec.blocked_len(n, bits, dim)
        @test isempty(blocked_codes(TurboQuantIndex(dim, bits)))
        @test isempty(blocked_codes(TurboQuantIndex(bits)))
    end

    @testset "codebook_for_write" begin
        b, c = codebook_for_write(idx)
        @test b == codebook(bits, dim)[1]
        @test c == codebook(bits, dim)[2]
        # committed indexes (even empty ones) embed the canonical codebook
        eb, ec = codebook_for_write(TurboQuantIndex(dim, bits))
        @test eb == codebook(bits, dim)[1]
        @test ec == codebook(bits, dim)[2]
        # lazy indexes return sized zero placeholders and write no codebook
        lb, lc = codebook_for_write(TurboQuantIndex(bits))
        @test length(lb) == (1 << bits) - 1 && all(iszero, lb)
        @test length(lc) == 1 << bits && all(iszero, lc)
    end

    @testset "serialized_len is exact" begin
        @test serialized_len(idx) == length(to_bytes(idx))
        lazy = TurboQuantIndex(bits)
        @test serialized_len(lazy) == length(to_bytes(lazy))
        cidx = TurboQuantIndex(dim, bits)
        calibrate!(cidx, X)
        add!(cidx, X)
        @test serialized_len(cidx) == length(to_bytes(cidx))
        m = IdMapIndex(dim, bits)
        add_with_ids!(m, X, UInt64.(1:n))
        @test serialized_len(m) == length(to_bytes(m))
    end

    @testset "IO-generic write and load" begin
        io = IOBuffer()
        write_index(io, idx)
        @test take!(io) == to_bytes(idx)

        loaded = load_index(IOBuffer(to_bytes(idx)))
        s1, i1 = search(idx, X, 5)
        s2, i2 = search(loaded, X, 5)
        @test s1 == s2 && i1 == i2

        m = IdMapIndex(dim, bits)
        add_with_ids!(m, X, UInt64.(7:(7 + n - 1)))
        io2 = IOBuffer()
        write_idmap(io2, m)
        m2 = load_idmap(IOBuffer(take!(io2)))
        @test search(m, X, 3) == search(m2, X, 3)

        @test_throws InvalidFileFormat load_index(IOBuffer(to_bytes(m)))
        @test_throws InvalidFileFormat load_idmap(IOBuffer(to_bytes(idx)))
    end

    @testset "is_addable" begin
        m = IdMapIndex(dim, bits)
        add_with_ids!(m, X[1:2, :], UInt64[10, 11])
        @test is_addable(m, UInt64[12, 13])
        @test is_addable(m, UInt64[])
        @test !is_addable(m, UInt64[10])
        @test !is_addable(m, UInt64[12, 12])
    end

    @testset "first_invalid_coord" begin
        clean = ones(Float32, dim * 3)
        @test first_invalid_coord(clean, dim) === nothing
        bad = copy(clean)
        bad[2 * dim + 6] = NaN32
        r = first_invalid_coord(bad, dim)
        @test r.vector_index == 3
        @test r.coord_index == 6
        @test isnan(r.value)
        huge = copy(clean)
        huge[1] = 1.0f16
        @test first_invalid_coord(huge, dim).value == 1.0f16
        @test_throws ArgumentError first_invalid_coord(clean, dim + 1)
    end

    @testset "state probes and constants" begin
        @test is_packed_ready(idx)
        @test is_slots_ready(IdMapIndex(dim, bits))
        @test MIN_INPUT_NORM == 1.0f-10
        @test MIN_CALIBRATION_ROWS == 2
        @test RECOMMENDED_CALIBRATION_ROWS == 1000
        @test !single_query_parallelizes(0)
        @test !single_query_parallelizes(1023 * 32)
        @test single_query_parallelizes(1023 * 32 + 1)
    end
end
