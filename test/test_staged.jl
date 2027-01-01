# Staged (sign-plane shortlist) search: opt-in approximate candidate set
# with exact scores; falls back to the exhaustive scan outside its gate.

function staged_cluster_corpus(rng, n, dim; nclusters = 24, noise = 0.35f0)
    C = randn(rng, Float32, nclusters, dim)
    X = Matrix{Float32}(undef, n, dim)
    lbl = rand(rng, 1:nclusters, n)
    for i in 1:n, d in 1:dim
        X[i, d] = C[lbl[i], d] + noise * randn(rng, Float32)
    end
    X
end

# Exact score for every slot, from a full exhaustive ranking.
function full_ranking_scores(idx, qrow)
    n = length(idx)
    s_all, i_all = search(idx, qrow, n)
    lookup = Vector{Float32}(undef, n)
    @inbounds for j in 1:n
        lookup[i_all[j]] = s_all[j]
    end
    lookup
end

@testset "staged search" begin
    rng = MersenneTwister(0x57A6ED)
    dim, n, k = 64, 33_000, 10
    X = staged_cluster_corpus(rng, n, dim)
    rows = rand(rng, 1:n, 8)
    Q = Matrix{Float32}(undef, 8, dim)
    for r in 1:8, d in 1:dim
        Q[r, d] = X[rows[r], d] + 0.08f0 * randn(rng, Float32)
    end

    @testset "shortlist heap keeps the total-order top" begin
        vals = [(Float32(((i * 5) % 7)), i) for i in 1:40]
        hs = TurboVec.Shortlist(5)
        for (s, i) in vals
            TurboVec.insert_result!(hs, s, i)
        end
        kept = Set(hs.indices[1:(hs.size)])
        ranked = sort(vals; by = x -> (-x[1], x[2]))[1:5]
        @test kept == Set([x[2] for x in ranked])

        # merging two partitions yields the same kept set
        a = TurboVec.Shortlist(5)
        b = TurboVec.Shortlist(5)
        for (j, (s, i)) in enumerate(vals)
            TurboVec.insert_result!(isodd(j) ? a : b, s, i)
        end
        c = TurboVec.Shortlist(5)
        TurboVec.merge_shortlist!(c, a)
        TurboVec.merge_shortlist!(c, b)
        @test Set(c.indices[1:(c.size)]) == kept
    end

    @testset "scores are exact for the returned slots" begin
        for bits in (4,)
            idx = TurboQuantIndex(dim, bits)
            add!(idx, X)
            se, ie = search(idx, Q, k)
            ss, is = search(idx, Q, k; staged = true)
            rec = sum(length(intersect(Set(ie[r, :]), Set(is[r, :])))
                      for r in 1:8) / (8 * k)
            @test rec >= 0.9
            # staged really took the shortlist route
            @test !(ss == se && is == ie)
            for r in 1:8
                @test issorted(ss[r, :]; rev = true)
            end
            lookup = full_ranking_scores(idx, vec(Q[1, :]))
            for j in 1:k
                @test ss[1, j] == lookup[is[1, j]]
            end
            # repeated and batch-vs-single agreement
            s2, i2 = search(idx, Q, k; staged = true)
            @test s2 == ss && i2 == is
            for r in (1, 5)
                sr, ir = search(idx, Q[r:r, :], k; staged = true)
                @test vec(sr) == ss[r, :] && vec(ir) == is[r, :]
            end
        end
        # 2-bit staged is gated off: the two-stage rescore measured slower
        # than the exhaustive scan, so staged=true matches exhaustive.
        idx2 = TurboQuantIndex(dim, 2)
        add!(idx2, X)
        @test search(idx2, Q, k; staged = true) == search(idx2, Q, k)
    end

    @testset "staged workspace reuse" begin
        idx = TurboQuantIndex(dim, 4)
        add!(idx, X)
        for _ in 1:3
            search(idx, Q, k; staged = true)
            search(idx, vec(Q[1, :]), k; staged = true)
        end
        @test (@allocated search(idx, Q, k; staged = true)) < 400_000
        @test (@allocated search(idx, vec(Q[1, :]), k; staged = true)) < 300_000
    end

    @testset "masked staged search" begin
        idx = TurboQuantIndex(dim, 4)
        add!(idx, X)
        mask = trues(n)
        mask[1:50] .= false             # n_allowed = 32_950 >= gate
        se, ie = search(idx, Q, k; mask = mask)
        ss, is = search(idx, Q, k; mask = mask, staged = true)
        @test all(mask[is])
        @test !(ss == se && is == ie)
        for r in 1:2
            @test issorted(ss[r, :]; rev = true)
        end
        sr, ir = search(idx, Q[1:1, :], k; mask = mask, staged = true)
        @test vec(sr) == ss[1, :] && vec(ir) == is[1, :]

        # a selective mask drops below the gate and matches exhaustive
        selective = falses(n)
        selective[1:100] .= true
        @test search(idx, Q, k; mask = selective, staged = true) ==
              search(idx, Q, k; mask = selective)
    end

    @testset "mutations invalidate the sign cache" begin
        idx = TurboQuantIndex(dim, 4)
        add!(idx, X)
        search(idx, Q[1:2, :], k; staged = true)
        @test idx.sign_planes !== nothing
        add!(idx, X[1:3, :])
        @test idx.sign_planes === nothing
        search(idx, Q[1:2, :], k; staged = true)
        @test idx.sign_planes !== nothing
        swap_remove!(idx, 2)
        @test idx.sign_planes === nothing
        search(idx, Q[1:2, :], k; staged = true)
        @test idx.sign_planes !== nothing
        calibrate!(idx, X[1:512, :])
        @test idx.sign_planes === nothing
        ss, is = search(idx, Q[1:2, :], k; staged = true)
        @test idx.sign_planes !== nothing
        lookup = full_ranking_scores(idx, vec(Q[1, :]))
        for j in 1:k
            @test ss[1, j] == lookup[is[1, j]]
        end
        empty!(idx)
        @test idx.sign_planes === nothing
        @test size(search(idx, Q[1:1, :], k; staged = true)[1], 2) == 0
    end

    @testset "fallbacks match the exhaustive scan" begin
        idx3 = TurboQuantIndex(dim, 3)
        add!(idx3, X)
        @test search(idx3, Q, k; staged = true) == search(idx3, Q, k)

        small = TurboQuantIndex(dim, 4)
        add!(small, X[1:2000, :])
        @test search(small, Q, k; staged = true) == search(small, Q, k)

        @test !TurboVec._staged_applies(4, 2000, k)
        @test !TurboVec._staged_applies(4, 33_000, n)
        @test TurboVec._staged_applies(4, 33_000, k)
        @test !TurboVec._staged_applies(2, 33_000, k)
        @test !TurboVec._staged_applies(2, 1_000_000, k)
        @test !TurboVec._staged_applies(3, 33_000, k)
        # shortlist must be at most 1/128 of the allowed slots
        @test !TurboVec._staged_applies(4, 33_000, 64)
        @test !TurboVec._staged_applies(4, 100_000, 64)
        @test TurboVec._staged_applies(4, 100_000, k)
    end

    @testset "concurrent first staged search builds one cache safely" begin
        idx = TurboQuantIndex(dim, 4)
        add!(idx, X)
        ref_s, ref_i = search(idx, Q, k; staged = true)
        idx2 = TurboQuantIndex(dim, 4)
        add!(idx2, X)
        @test idx2.sign_planes === nothing
        results = Vector{Any}(undef, 6)
        Threads.@threads for t in 1:6
            results[t] = search(idx2, Q, k; staged = true)
        end
        for t in 1:6
            @test results[t][1] == ref_s && results[t][2] == ref_i
        end
    end

    @testset "IdMap staged search and allowlist" begin
        ids = UInt64.(1:n)
        m = IdMapIndex(dim, 4)
        add_with_ids!(m, X, ids)
        allowed = ids[51:n]               # 32_950 ids >= gate
        s, got = search(m, Q, k; allowlist = allowed, staged = true)
        @test all(in(allowed), got)
        @test issorted(s[1, :]; rev = true)
        s2, got2 = search(m, Q, k; allowlist = allowed, staged = true)
        @test s2 == s && got2 == got

        # exhaustive masked ranking on one query gives the exact score by id
        mask = falses(n)
        mask[51:n] .= true
        s_exp, i_exp = search(m.inner, Q[1:1, :], n - 50; mask = mask)
        score_of_id = Dict{UInt64,Float32}()
        for j in 1:(n - 50)
            score_of_id[ids[i_exp[1, j]]] = s_exp[1, j]
        end
        for j in 1:k
            @test s[1, j] == score_of_id[got[1, j]]
        end
    end
end
