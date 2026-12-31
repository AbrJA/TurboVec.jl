@testset "codebook" begin
    for bits in 2:4, dim in (8, 128, 200, 768, 1536)
        b, c = codebook(bits, dim)
        @test length(b) == (1 << bits) - 1
        @test length(c) == 1 << bits
        @test issorted(b)
        @test issorted(c)
        for i in eachindex(b)
            @test reinterpret(UInt32, b[i]) ==
                  reinterpret(UInt32, (c[i] + c[i + 1]) * 0.5f0)
        end
    end

    # memoized: identical arrays, no re-solve
    b1, c1 = codebook(4, 768)
    b2, c2 = codebook(4, 768)
    @test b1 == b2 && c1 == c2

    # returned arrays are copies: mutating them cannot poison the memo or
    # any index built from the codebook
    canon_b, canon_c = codebook(4, 768)
    grabbed_b, grabbed_c = codebook(4, 768)
    grabbed_b[1] = -99.0f0
    grabbed_c[1] = -99.0f0
    fresh_b, fresh_c = codebook(4, 768)
    @test fresh_b == canon_b && fresh_c == canon_c
    idx = TurboQuantIndex(768, 4)
    @test idx.boundaries == canon_b && idx.centroids == canon_c

    @test_throws ArgumentError codebook(1, 768)
    @test_throws ArgumentError codebook(5, 768)
    @test_throws ArgumentError codebook(2, 0)
    @test_throws ArgumentError codebook(2, 12)
    @test_throws ArgumentError codebook(2, MAX_DIM + 8)

    # centroids are symmetric around zero for the symmetric Beta
    _, c = codebook(4, 200)
    @test maximum(abs.(c .+ reverse(c))) < 1e-5
end
