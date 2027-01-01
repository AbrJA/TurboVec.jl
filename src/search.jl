# Search: rotate the query, build the u8 nibble LUTs, scan the blocked
# codes with exact integer accumulation, and collect the top-k.
#
# Two scan kernels share the same semantics and produce bit-identical
# scores: a portable scalar kernel (one 256-entry combined table lookup
# per code byte) and an AVX2 kernel that resolves 32 code bytes per
# `vpshufb` against the 16-entry nibble tables. The AVX2 path is chosen
# once per process from the host CPU.

"""Per-query tables and score constants shared by both scan kernels."""
struct PreparedLut
    table::Vector{UInt8}   # 32 nibble-table bytes per group (the AVX2 input)
    comb::Vector{UInt8}    # 256 combined-entry bytes per group (the scalar input)
    scale::Float32
    bias::Float32
    ng::Int
end

"""Index-level scan state shared by every kernel: the blocked codes, the
per-vector scales, the vector count and the byte-group count. Built once
per search; per-query tables and constants live in `PreparedLut`."""
struct ScanCtx
    codes::Vector{UInt8}
    scales::Vector{Float32}
    n::Int
    ng::Int
end

function ScanCtx(index::TurboQuantIndex)
    ScanCtx(index.codes, index.scales, index.n,
            n_byte_groups(index.dim, index.bit_width))
end

@inline function _mask_allows(mask::Vector{UInt64}, slot0::Int)
    @inbounds (mask[(slot0 >> 6) + 1] >> (slot0 & 63)) & 0x1 != 0x0
end

@inline function _mask_block_allows(mask::Vector{UInt64}, base_vec::Int)
    @inbounds ((mask[(base_vec >> 6) + 1] >> (base_vec & 63)) & 0xFFFF_FFFF) != 0x0
end

"""Blocks a packed mask leaves with at least one allowed slot (every block
without a mask). One mask word covers two 32-vector blocks; each half-word
is tested once, as in the scan's own block skip."""
@inline function _allowed_blocks(mask::Nothing, n_blocks::Int)
    n_blocks
end

function _allowed_blocks(mask::Vector{UInt64}, n_blocks::Int)
    count = 0
    @inbounds for w in mask
        count += (w & 0xFFFF_FFFF) != 0
        count += (w >> 32) != 0
    end
    min(count, n_blocks)
end

"""Pack a one-bool-per-slot mask into the little-endian bitset the scan reads."""
function pack_mask(mask::AbstractVector{Bool})
    n = length(mask)
    words = zeros(UInt64, cld(n, 64))
    @inbounds for i in 1:n
        mask[i] || continue
        s = i - 1
        words[(s >> 6) + 1] |= UInt64(1) << (s & 63)
    end
    words
end

# ── scalar kernel ──────────────────────────────────────────────────────────

@inline function _scan_blocks_scalar!(topk, prep::PreparedLut, ctx::ScanCtx,
                                      bfirst::Int, blast::Int, acc::Vector{Int32},
                                      mask::M) where {M}
    comb = prep.comb
    codes = ctx.codes
    scales = ctx.scales
    ng = ctx.ng
    n = ctx.n
    bias = prep.bias
    scale = prep.scale
    @inbounds for b in bfirst:(blast - 1)
        base_vec = b * BLOCK
        if M !== Nothing
            _mask_block_allows(mask, base_vec) || continue
        end
        fill!(acc, 0)
        base = b * ng * BLOCK
        comb_base = 0
        for g in 0:(ng - 1)
            baseg = base + g * BLOCK
            if M === Nothing
                @simd for l in 1:BLOCK
                    acc[l] += Int32(comb[comb_base + Int(codes[baseg + l]) + 1])
                end
            else
                for l in 1:BLOCK
                    acc[l] += Int32(comb[comb_base + Int(codes[baseg + l]) + 1])
                end
            end
            comb_base += 256
        end
        vi0 = base_vec
        if M === Nothing
            for l in 1:BLOCK
                vi = vi0 + l
                vi > n && break
                insert_result!(topk, (scale * Float32(acc[l]) + bias) * scales[vi],
                               vi - 1)
            end
        else
            for l in 1:BLOCK
                vi = vi0 + l
                vi > n && break
                _mask_allows(mask, vi - 1) || continue
                insert_result!(topk, (scale * Float32(acc[l]) + bias) * scales[vi],
                               vi - 1)
            end
        end
    end
    nothing
end

# ── AVX2 kernel ────────────────────────────────────────────────────────────

function _scan_blocks_avx2!(topk, prep::PreparedLut, ctx::ScanCtx,
                            bfirst::Int, blast::Int, mask::M,
                            out::Vector{Float32}) where {M}
    table = prep.table
    codes = ctx.codes
    scales = ctx.scales
    ng = ctx.ng
    n = ctx.n
    bias = prep.bias
    scale = prep.scale
    GC.@preserve codes table out begin
        pc = pointer(codes)
        pl = pointer(table)
        po = pointer(out)
        for b in bfirst:(blast - 1)
            base_vec = b * BLOCK
            if M !== Nothing
                _mask_block_allows(mask, base_vec) || continue
            end
            scan_block_avx2!(pc + b * ng * BLOCK, pl, ng, scale, bias, po)
            vi0 = base_vec
            if M === Nothing
                @inbounds for l in 1:BLOCK
                    vi = vi0 + l
                    vi > n && break
                    insert_result!(topk, out[l] * scales[vi], vi - 1)
                end
            else
                @inbounds for l in 1:BLOCK
                    vi = vi0 + l
                    vi > n && break
                    _mask_allows(mask, vi - 1) || continue
                    insert_result!(topk, out[l] * scales[vi], vi - 1)
                end
            end
        end
    end
    nothing
end

# aarch64 twin of the AVX2 single-block kernel.
function _scan_blocks_neon!(topk, prep::PreparedLut, ctx::ScanCtx,
                            bfirst::Int, blast::Int, mask::M,
                            out::Vector{Float32}) where {M}
    table = prep.table
    codes = ctx.codes
    scales = ctx.scales
    ng = ctx.ng
    n = ctx.n
    bias = prep.bias
    scale = prep.scale
    GC.@preserve codes table out begin
        pc = pointer(codes)
        pl = pointer(table)
        po = pointer(out)
        for b in bfirst:(blast - 1)
            base_vec = b * BLOCK
            if M !== Nothing
                _mask_block_allows(mask, base_vec) || continue
            end
            scan_block_neon!(pc + b * ng * BLOCK, pl, ng, scale, bias, po)
            vi0 = base_vec
            if M === Nothing
                @inbounds for l in 1:BLOCK
                    vi = vi0 + l
                    vi > n && break
                    insert_result!(topk, out[l] * scales[vi], vi - 1)
                end
            else
                @inbounds for l in 1:BLOCK
                    vi = vi0 + l
                    vi > n && break
                    _mask_allows(mask, vi - 1) || continue
                    insert_result!(topk, out[l] * scales[vi], vi - 1)
                end
            end
        end
    end
    nothing
end

@inline function _insert_lanes!(topk, out::Vector{Float32}, off::Int,
                                base_vec::Int, ctx::ScanCtx, mask::M) where {M}
    n = ctx.n
    scales = ctx.scales
    @inbounds for l in 1:BLOCK
        vi = base_vec + l
        vi > n && break
        if M !== Nothing
            _mask_allows(mask, vi - 1) || continue
        end
        insert_result!(topk, out[off + l - 1] * scales[vi], vi - 1)
    end
    nothing
end

# Two 32-vector blocks per pass through the AVX-512 pair kernel, falling
# back to the single-block AVX2 kernel for a leftover tail block.
function _scan_blocks_avx512!(topk, prep::PreparedLut, ctx::ScanCtx,
                              bfirst::Int, blast::Int, mask::M,
                              out::Vector{Float32}) where {M}
    table = prep.table
    codes = ctx.codes
    scales = ctx.scales
    ng = ctx.ng
    n = ctx.n
    bias = prep.bias
    scale = prep.scale
    stride = ng * BLOCK
    GC.@preserve codes table out begin
        pc = pointer(codes)
        pl = pointer(table)
        po = pointer(out)
        b = bfirst
        while b < blast
            base_vec = b * BLOCK
            if b + 1 < blast
                if M !== Nothing &&
                   !_mask_block_allows(mask, base_vec) &&
                   !_mask_block_allows(mask, base_vec + BLOCK)
                    b += 2
                    continue
                end
                scan_pair_avx512!(pc + b * stride, pc + (b + 1) * stride, pl,
                                  ng, scale, bias, po)
                _insert_lanes!(topk, out, 1, base_vec, ctx, mask)
                _insert_lanes!(topk, out, BLOCK + 1, base_vec + BLOCK, ctx, mask)
                b += 2
            else
                scan_block_avx2!(pc + b * stride, pl, ng, scale, bias, po)
                _insert_lanes!(topk, out, 1, base_vec, ctx, mask)
                b += 1
            end
        end
    end
    nothing
end

@inline function _scan_blocks!(topk, prep::PreparedLut, ctx::ScanCtx,
                               bfirst::Int, blast::Int, mask::M,
                               out::Vector{Float32}) where {M}
    if HAS_AVX512BW
        _scan_blocks_avx512!(topk, prep, ctx, bfirst, blast, mask, out)
    elseif HAS_AVX2
        _scan_blocks_avx2!(topk, prep, ctx, bfirst, blast, mask, out)
    elseif HAS_NEON
        _scan_blocks_neon!(topk, prep, ctx, bfirst, blast, mask, out)
    else
        acc = Vector{Int32}(undef, BLOCK)
        _scan_blocks_scalar!(topk, prep, ctx, bfirst, blast, acc, mask)
    end
    nothing
end

# ── query preparation ──────────────────────────────────────────────────────

"""
Per-worker reusable buffers for batch query preparation. `q`/`rot` and the
LUT build scratch are shared sequentially by the queries of a chunk; each
query has its own `table` slot so the tables stay live through a paired
or quad scan (AVX-512BW holds up to four queries at once; other hosts
keep the extra slots empty). Buffers are overwritten by `_prepare_lut!`,
so a workspace must not be shared across concurrent tasks.
"""
struct LutWorkspace
    q::Vector{Float32}
    rot::Vector{Float32}
    scratch::LutScratch
    tableA::Vector{UInt8}
    tableB::Vector{UInt8}
    tableC::Vector{UInt8}
    tableD::Vector{UInt8}
    combA::Vector{UInt8}
    combB::Vector{UInt8}
    combC::Vector{UInt8}
    combD::Vector{UInt8}
    outA::Vector{Float32}
    outB::Vector{Float32}
    outC::Vector{Float32}
    outD::Vector{Float32}
end

function LutWorkspace(dim::Int, bits::Int)
    ng = n_byte_groups(dim, bits)
    # Nibble hosts never build the scalar comb table, so ncomb is 0 there.
    ncomb = uses_nibble_kernels() ? 0 : 256 * ng
    # Only the AVX-512BW batch path holds four queries at once.
    nq_tables = HAS_AVX512BW ? 4 : 2
    LutWorkspace(Vector{Float32}(undef, dim), Vector{Float32}(undef, dim),
                 LutScratch(bits),
                 Vector{UInt8}(undef, 32 * ng), Vector{UInt8}(undef, 32 * ng),
                 nq_tables == 4 ? Vector{UInt8}(undef, 32 * ng) : UInt8[],
                 nq_tables == 4 ? Vector{UInt8}(undef, 32 * ng) : UInt8[],
                 Vector{UInt8}(undef, ncomb), Vector{UInt8}(undef, ncomb),
                 nq_tables == 4 ? Vector{UInt8}(undef, ncomb) : UInt8[],
                 nq_tables == 4 ? Vector{UInt8}(undef, ncomb) : UInt8[],
                 Vector{Float32}(undef, 64), Vector{Float32}(undef, 64),
                 nq_tables == 4 ? Vector{Float32}(undef, 64) : Float32[],
                 nq_tables == 4 ? Vector{Float32}(undef, 64) : Float32[])
end

# Fill `q` with the rotated, TQ+-inverse-calibrated query (using `rot` as
# scratch) and return the TQ+ bias correction.
function _rotate_query!(index::TurboQuantIndex, qrow::AbstractVector{Float32},
                        q::Vector{Float32}, rot::Vector{Float32})
    dim = index.dim
    @inbounds for d in 1:dim
        q[d] = qrow[d]
    end
    apply_scaled_into!(index.rotation::Rotation, q, 1.0f0, q, rot)
    bias_corr = 0.0f0
    if !isempty(index.tqplus_shift)
        shift = index.tqplus_shift
        scale_tq = index.tqplus_scale
        bc = 0.0
        @inbounds for d in 1:dim
            bc -= Float64(q[d]) * Float64(shift[d])
            q[d] = q[d] / scale_tq[d]
        end
        bias_corr = Float32(bc)
    end
    bias_corr
end

# Fill the classic query tables from a calibrated query `q`, folding the
# TQ+ bias correction into the LUT bias.
function _lut_from_query!(index::TurboQuantIndex, q::Vector{Float32},
                          sc::LutScratch, table::Vector{UInt8},
                          comb::Vector{UInt8}, bias_corr::Float32)
    dim = index.dim
    bits = index.bit_width
    ng = n_byte_groups(dim, bits)
    scale, bias = if bits == 4
        build_query_lut!(table, sc, q, index.centroids, dim, Val(4))
    elseif bits == 3
        build_query_lut!(table, sc, q, index.centroids, dim, Val(3))
    else
        build_query_lut!(table, sc, q, index.centroids, dim, Val(2))
    end
    # The 256-entry combined table per byte group is the scalar kernel's
    # input only; hosts with nibble kernels never read it, so they skip
    # building it entirely (at dim 768 / 4-bit that is ~100 KB per query).
    if !uses_nibble_kernels()
        _build_comb!(comb, table, ng)
    end
    PreparedLut(table, comb, scale, bias + bias_corr, ng)
end

"""
    _prepare_lut!(index, qrow, q, rot, sc, table, comb) -> PreparedLut

Rotate `qrow` using `q`/`rot` as working buffers, apply the TQ+ inverse
calibration, fill `table` (and `comb` on scalar hosts) and return a
`PreparedLut` aliasing those buffers.
"""
function _prepare_lut!(index::TurboQuantIndex, qrow::AbstractVector{Float32},
                       q::Vector{Float32}, rot::Vector{Float32},
                       sc::LutScratch, table::Vector{UInt8},
                       comb::Vector{UInt8})
    bias_corr = _rotate_query!(index, qrow, q, rot)
    _lut_from_query!(index, q, sc, table, comb, bias_corr)
end

"""Allocating one-shot `_prepare_lut!`: fresh buffers for a single query."""
function _prepare_lut(index::TurboQuantIndex, qrow::AbstractVector{Float32},
                      q::Vector{Float32}, scratch::Vector{Float32})
    dim = index.dim
    bits = index.bit_width
    ng = n_byte_groups(dim, bits)
    table = Vector{UInt8}(undef, 32 * ng)
    comb = uses_nibble_kernels() ? UInt8[] : Vector{UInt8}(undef, 256 * ng)
    _prepare_lut!(index, qrow, q, scratch, LutScratch(bits), table, comb)
end

"""Fill the 256-entry combined table per byte group (scalar-kernel input)."""
function _build_comb!(comb::Vector{UInt8}, table::Vector{UInt8}, ng::Int)
    @inbounds for g in 0:(ng - 1)
        lb = g * 32
        cb = g * 256
        for byte in 0:255
            comb[cb + byte + 1] = table[lb + (byte >> 4) + 1] +
                                  table[lb + 16 + (byte & 0x0f) + 1]
        end
    end
    comb
end

"""Allocating `_build_comb!` (used by kernel-parity tests)."""
function _build_comb(table::Vector{UInt8}, ng::Int)
    _build_comb!(Vector{UInt8}(undef, 256 * ng), table, ng)
end

# ── per-query search ───────────────────────────────────────────────────────

"""Minimum number of 32-vector blocks at which a single query splits its scan."""
const SINGLE_QUERY_PARALLEL_MIN_BLOCKS = 1024

"""
    single_query_parallelizes(n_vectors) -> Bool

Whether a single-query search over `n_vectors` vectors splits its block
range across worker tasks: true once the index spans at least
`SINGLE_QUERY_PARALLEL_MIN_BLOCKS` 32-vector blocks (the first such
count is 32 737 vectors, since partial blocks count). Batch searches
parallelize per query pair instead and ignore this rule.
"""
function single_query_parallelizes(n_vectors::Integer)
    n_blocks(Int(n_vectors)) >= SINGLE_QUERY_PARALLEL_MIN_BLOCKS
end

"""
    single_query_parallelizes_masked(n_vectors, mask = nothing) -> Bool

Whether a masked single-query search over `n_vectors` vectors splits its
block range across worker tasks. Like [`single_query_parallelizes`](@ref)
but counts only the 32-vector blocks the `mask` leaves with at least one
allowed slot: a selective mask leaves a scan that is cheap to run serially,
so it stays on the calling thread whatever the index size, while a dense
mask keeps the parallel scan. `mask === nothing` is the unmasked rule.
"""
function single_query_parallelizes_masked(n_vectors::Integer,
                                          mask::Union{Nothing,
                                                      AbstractVector{Bool}} = nothing)
    n = Int(n_vectors)
    n >= 0 || throw(ArgumentError("n_vectors must be nonnegative, got $n_vectors"))
    nb = n_blocks(n)
    mask === nothing && return nb >= SINGLE_QUERY_PARALLEL_MIN_BLOCKS
    length(mask) == n || throw(MaskLengthMismatch(n, length(mask)))
    allowed = 0
    @inbounds begin
        i = 1
        while i <= n
            stop = min(i + BLOCK - 1, n)
            block_allows = false
            for j in i:stop
                if mask[j]
                    block_allows = true
                    break
                end
            end
            allowed += block_allows
            i = stop + 1
        end
    end
    allowed >= SINGLE_QUERY_PARALLEL_MIN_BLOCKS
end

# Scan one query's tables into collector `h` (TopK or Shortlist),
# splitting the block axis across workers when the caller allows it and
# the mask leaves at least the parallel gate's worth of blocks. A
# selective mask leaves few blocks to visit, so it stays on the calling
# thread rather than paying the pool handoff.
function _collect_scan!(ctx::ScanCtx, prep::PreparedLut, h::H,
                        block_parallel::Bool,
                        mask::Union{Nothing,Vector{UInt64}},
                        out::Vector{Float32}) where {H}
    nb = n_blocks(ctx.n)
    allowed = _allowed_blocks(mask, nb)
    if block_parallel && Threads.nthreads() > 1 &&
       allowed >= SINGLE_QUERY_PARALLEL_MIN_BLOCKS
        nt = min(Threads.nthreads(), nb)
        stride = cld(nb, nt)
        results = [_collector_like(h) for _ in 1:nt]
        tasks = Task[]
        for t in 1:nt
            b0 = (t - 1) * stride
            b1 = min(b0 + stride, nb)
            b0 >= b1 && continue
            r = results[t]
            push!(tasks,
                  Threads.@spawn begin
                      tout = Vector{Float32}(undef, 64)
                      _scan_blocks!(r, prep, ctx, b0, b1, mask, tout)
                  end)
        end
        foreach(wait, tasks)
        for t in 1:nt
            results[t].size > 0 && _merge_collector!(h, results[t])
        end
    else
        _scan_blocks!(h, prep, ctx, 0, nb, mask, out)
    end
    h
end

function _collect_one!(index::TurboQuantIndex, prep::PreparedLut, k::Int,
                       block_parallel::Bool,
                       mask::Union{Nothing,Vector{UInt64}},
                       out::Vector{Float32})
    h = _collect_scan!(ScanCtx(index), prep, TopK(k), block_parallel, mask, out)
    sorted_results(h)
end

function _search_one!(index::TurboQuantIndex, qrow::AbstractVector{Float32}, k::Int,
                      block_parallel::Bool = true,
                      mask::Union{Nothing,Vector{UInt64}} = nothing)
    dim = index.dim
    q = Vector{Float32}(undef, dim)
    rot = Vector{Float32}(undef, dim)
    prep = _prepare_lut(index, qrow, q, rot)
    _collect_one!(index, prep, k, block_parallel, mask,
                  Vector{Float32}(undef, 64))
end

# Batch-path single query: reuses the worker's workspace buffers.
function _search_one_ws!(index::TurboQuantIndex, qrow::AbstractVector{Float32},
                         k::Int, mask::Union{Nothing,Vector{UInt64}},
                         ws::LutWorkspace)
    prep = _prepare_lut!(index, qrow, ws.q, ws.rot, ws.scratch,
                         ws.tableA, ws.combA)
    _collect_one!(index, prep, k, false, mask, ws.outA)
end

@inline function _write_row!(scores::Matrix{Float32}, indices::Matrix{Int},
                             qi::Int, s::Vector{Float32}, ix::Vector{Int},
                             k_eff::Int)
    @inbounds for j in 1:k_eff
        scores[qi, j] = s[j]
        indices[qi, j] = ix[j] + 1
    end
    nothing
end

# Two queries per code pass: the pair kernel shuffles each 64-code chunk
# against both queries' tables, so a pair costs ~1.4 single-query scans
# and reads the codes once. Same integer sums, so results are identical
# to two independent searches.
function _scan_two_avx512!(topkA::TopK, topkB::TopK, prepA::PreparedLut,
                           prepB::PreparedLut, ctx::ScanCtx, n_blocks::Int,
                           mask::M, outA::Vector{Float32},
                           outB::Vector{Float32}) where {M}
    codes = ctx.codes
    scales = ctx.scales
    n = ctx.n
    ng = prepA.ng
    stride = ng * BLOCK
    GC.@preserve codes outA outB begin
        pc = pointer(codes)
        pla = pointer(prepA.table)
        plb = pointer(prepB.table)
        poa = pointer(outA)
        pob = pointer(outB)
        b = 0
        while b < n_blocks
            base_vec = b * BLOCK
            if b + 1 < n_blocks
                if M !== Nothing &&
                   !_mask_block_allows(mask, base_vec) &&
                   !_mask_block_allows(mask, base_vec + BLOCK)
                    b += 2
                    continue
                end
                scan_pair2_avx512!(pc + b * stride, pc + (b + 1) * stride,
                                   pla, plb, ng, prepA.scale, prepA.bias,
                                   prepB.scale, prepB.bias, poa, pob)
                _insert_lanes!(topkA, outA, 1, base_vec, ctx, mask)
                _insert_lanes!(topkA, outA, BLOCK + 1, base_vec + BLOCK, ctx, mask)
                _insert_lanes!(topkB, outB, 1, base_vec, ctx, mask)
                _insert_lanes!(topkB, outB, BLOCK + 1, base_vec + BLOCK, ctx, mask)
                b += 2
            else
                scan_block_avx2!(pc + b * stride, pla, ng, prepA.scale,
                                 prepA.bias, poa)
                _insert_lanes!(topkA, outA, 1, base_vec, ctx, mask)
                scan_block_avx2!(pc + b * stride, plb, ng, prepB.scale,
                                 prepB.bias, pob)
                _insert_lanes!(topkB, outB, 1, base_vec, ctx, mask)
                b += 1
            end
        end
    end
    nothing
end

function _search_two!(index::TurboQuantIndex, qrowA::AbstractVector{Float32},
                      qrowB::AbstractVector{Float32}, k::Int, mask::M,
                      ws::LutWorkspace) where {M}
    prepA = _prepare_lut!(index, qrowA, ws.q, ws.rot, ws.scratch,
                          ws.tableA, ws.combA)
    prepB = _prepare_lut!(index, qrowB, ws.q, ws.rot, ws.scratch,
                          ws.tableB, ws.combB)
    ctx = ScanCtx(index)
    topkA = TopK(k)
    topkB = TopK(k)
    if HAS_AVX512BW
        _scan_two_avx512!(topkA, topkB, prepA, prepB, ctx, index.n_blocks,
                          mask, ws.outA, ws.outB)
    elseif HAS_AVX2
        _scan_two_avx2!(topkA, topkB, prepA, prepB, ctx, index.n_blocks,
                        mask, ws.outA, ws.outB)
    else
        _scan_two_neon!(topkA, topkB, prepA, prepB, ctx, index.n_blocks,
                        mask, ws.outA, ws.outB)
    end
    (sorted_results(topkA), sorted_results(topkB))
end

# Four queries per code pass on AVX-512BW: pairs of blocks are scored for
# all four queries from one code load; an odd trailing block is scored
# with the single-block AVX2 kernel.
function _scan_quad_avx512!(topkA::TopK, topkB::TopK, topkC::TopK, topkD::TopK,
                            prepA::PreparedLut, prepB::PreparedLut,
                            prepC::PreparedLut, prepD::PreparedLut,
                            ctx::ScanCtx, n_blocks::Int, mask::M,
                            outA::Vector{Float32}, outB::Vector{Float32},
                            outC::Vector{Float32}, outD::Vector{Float32}) where {M}
    codes = ctx.codes
    ng = ctx.ng
    stride = ng * BLOCK
    n_pair_blocks = n_blocks - (isodd(n_blocks) ? 1 : 0)
    GC.@preserve codes outA outB outC outD prepA prepB prepC prepD begin
        pcodes = pointer(codes)
        pA = pointer(prepA.table)
        pB = pointer(prepB.table)
        pC = pointer(prepC.table)
        pD = pointer(prepD.table)
        poA = pointer(outA)
        poB = pointer(outB)
        poC = pointer(outC)
        poD = pointer(outD)
        b = 0
        while b < n_pair_blocks
            base_vec = b * BLOCK
            if M !== Nothing &&
               !_mask_block_allows(mask, base_vec) &&
               !_mask_block_allows(mask, base_vec + BLOCK)
                b += 2
                continue
            end
            scan_quad_avx512!(pcodes + b * stride, pA, pB, pC, pD, ng,
                              prepA.scale, prepA.bias, prepB.scale, prepB.bias,
                              prepC.scale, prepC.bias, prepD.scale, prepD.bias,
                              poA, poB, poC, poD)
            _insert_lanes!(topkA, outA, 1, base_vec, ctx, mask)
            _insert_lanes!(topkA, outA, BLOCK + 1, base_vec + BLOCK, ctx, mask)
            _insert_lanes!(topkB, outB, 1, base_vec, ctx, mask)
            _insert_lanes!(topkB, outB, BLOCK + 1, base_vec + BLOCK, ctx, mask)
            _insert_lanes!(topkC, outC, 1, base_vec, ctx, mask)
            _insert_lanes!(topkC, outC, BLOCK + 1, base_vec + BLOCK, ctx, mask)
            _insert_lanes!(topkD, outD, 1, base_vec, ctx, mask)
            _insert_lanes!(topkD, outD, BLOCK + 1, base_vec + BLOCK, ctx, mask)
            b += 2
        end
        if b < n_blocks
            base_vec = b * BLOCK
            if M === Nothing || _mask_block_allows(mask, base_vec)
                scan_block_avx2!(pcodes + b * stride, pA, ng, prepA.scale,
                                 prepA.bias, poA)
                scan_block_avx2!(pcodes + b * stride, pB, ng, prepB.scale,
                                 prepB.bias, poB)
                scan_block_avx2!(pcodes + b * stride, pC, ng, prepC.scale,
                                 prepC.bias, poC)
                scan_block_avx2!(pcodes + b * stride, pD, ng, prepD.scale,
                                 prepD.bias, poD)
                _insert_lanes!(topkA, outA, 1, base_vec, ctx, mask)
                _insert_lanes!(topkB, outB, 1, base_vec, ctx, mask)
                _insert_lanes!(topkC, outC, 1, base_vec, ctx, mask)
                _insert_lanes!(topkD, outD, 1, base_vec, ctx, mask)
            end
        end
    end
    nothing
end

function _search_quad!(index::TurboQuantIndex, qrowA::AbstractVector{Float32},
                       qrowB::AbstractVector{Float32},
                       qrowC::AbstractVector{Float32},
                       qrowD::AbstractVector{Float32}, k::Int, mask::M,
                       ws::LutWorkspace) where {M}
    prepA = _prepare_lut!(index, qrowA, ws.q, ws.rot, ws.scratch,
                          ws.tableA, ws.combA)
    prepB = _prepare_lut!(index, qrowB, ws.q, ws.rot, ws.scratch,
                          ws.tableB, ws.combB)
    prepC = _prepare_lut!(index, qrowC, ws.q, ws.rot, ws.scratch,
                          ws.tableC, ws.combC)
    prepD = _prepare_lut!(index, qrowD, ws.q, ws.rot, ws.scratch,
                          ws.tableD, ws.combD)
    ctx = ScanCtx(index)
    topkA = TopK(k)
    topkB = TopK(k)
    topkC = TopK(k)
    topkD = TopK(k)
    _scan_quad_avx512!(topkA, topkB, topkC, topkD, prepA, prepB, prepC, prepD,
                       ctx, index.n_blocks, mask, ws.outA, ws.outB,
                       ws.outC, ws.outD)
    (sorted_results(topkA), sorted_results(topkB),
     sorted_results(topkC), sorted_results(topkD))
end

# AVX2 twin of the two-query pass: one 32-code block per iteration is
# scored against both queries, so the codes are read once per pair.
function _scan_two_avx2!(topkA::TopK, topkB::TopK, prepA::PreparedLut,
                         prepB::PreparedLut, ctx::ScanCtx, n_blocks::Int,
                         mask::M, outA::Vector{Float32},
                         outB::Vector{Float32}) where {M}
    codes = ctx.codes
    scales = ctx.scales
    ng = prepA.ng
    stride = ng * BLOCK
    GC.@preserve codes outA outB begin
        pc = pointer(codes)
        pla = pointer(prepA.table)
        plb = pointer(prepB.table)
        poa = pointer(outA)
        pob = pointer(outB)
        for b in 0:(n_blocks - 1)
            base_vec = b * BLOCK
            if M !== Nothing && !_mask_block_allows(mask, base_vec)
                continue
            end
            scan_pair2_avx2!(pc + b * stride, pla, plb, ng, prepA.scale,
                             prepA.bias, prepB.scale, prepB.bias, poa, pob)
            _insert_lanes!(topkA, outA, 1, base_vec, ctx, mask)
            _insert_lanes!(topkB, outB, 1, base_vec, ctx, mask)
        end
    end
    nothing
end

# aarch64 twin of the two-query AVX2 pass.
function _scan_two_neon!(topkA::TopK, topkB::TopK, prepA::PreparedLut,
                         prepB::PreparedLut, ctx::ScanCtx, n_blocks::Int,
                         mask::M, outA::Vector{Float32},
                         outB::Vector{Float32}) where {M}
    codes = ctx.codes
    scales = ctx.scales
    ng = prepA.ng
    stride = ng * BLOCK
    GC.@preserve codes outA outB begin
        pc = pointer(codes)
        pla = pointer(prepA.table)
        plb = pointer(prepB.table)
        poa = pointer(outA)
        pob = pointer(outB)
        for b in 0:(n_blocks - 1)
            base_vec = b * BLOCK
            if M !== Nothing && !_mask_block_allows(mask, base_vec)
                continue
            end
            scan_pair2_neon!(pc + b * stride, pla, plb, ng, prepA.scale,
                             prepA.bias, prepB.scale, prepB.bias, poa, pob)
            _insert_lanes!(topkA, outA, 1, base_vec, ctx, mask)
            _insert_lanes!(topkB, outB, 1, base_vec, ctx, mask)
        end
    end
    nothing
end

function _search_batch!(index::TurboQuantIndex, queries::AbstractMatrix{Float32},
                        k_eff::Int, mask::Union{Nothing,Vector{UInt64}},
                        scores::Matrix{Float32}, indices::Matrix{Int}, nq::Int)
    if nq == 1
        s1, ix1 = _search_one!(index, view(queries, 1, :), k_eff, true, mask)
        _write_row!(scores, indices, 1, s1, ix1, k_eff)
    elseif HAS_AVX512BW
        _parallel_for(cld(nq, 4)) do lo, hi
            ws = LutWorkspace(index.dim, index.bit_width)
            for p in lo:hi
                q1 = 4p - 3
                if q1 + 3 <= nq
                    (sA, iA), (sB, iB), (sC, iC), (sD, iD) = _search_quad!(index,
                                                                           view(queries, q1,
                                                                                :),
                                                                           view(queries,
                                                                                q1 + 1, :),
                                                                           view(queries,
                                                                                q1 + 2, :),
                                                                           view(queries,
                                                                                q1 + 3, :),
                                                                           k_eff, mask, ws)
                    _write_row!(scores, indices, q1, sA, iA, k_eff)
                    _write_row!(scores, indices, q1 + 1, sB, iB, k_eff)
                    _write_row!(scores, indices, q1 + 2, sC, iC, k_eff)
                    _write_row!(scores, indices, q1 + 3, sD, iD, k_eff)
                else
                    tailq = q1
                    if q1 + 1 <= nq
                        (sA2, iA2), (sB2, iB2) = _search_two!(index, view(queries, q1, :),
                                                              view(queries, q1 + 1, :),
                                                              k_eff,
                                                              mask, ws)
                        _write_row!(scores, indices, q1, sA2, iA2, k_eff)
                        _write_row!(scores, indices, q1 + 1, sB2, iB2, k_eff)
                        tailq = q1 + 2
                    end
                    if tailq <= nq
                        sOne, iOne = _search_one_ws!(index, view(queries, tailq, :),
                                                     k_eff, mask, ws)
                        _write_row!(scores, indices, tailq, sOne, iOne, k_eff)
                    end
                end
            end
        end
    elseif uses_nibble_kernels()
        _parallel_for(cld(nq, 2)) do lo, hi
            ws = LutWorkspace(index.dim, index.bit_width)
            for p in lo:hi
                qa = 2p - 1
                qb = 2p
                if qb > nq
                    s, ix = _search_one_ws!(index, view(queries, qa, :), k_eff,
                                            mask, ws)
                    _write_row!(scores, indices, qa, s, ix, k_eff)
                else
                    (sA, iA), (sB, iB) = _search_two!(index, view(queries, qa, :),
                                                      view(queries, qb, :),
                                                      k_eff, mask, ws)
                    _write_row!(scores, indices, qa, sA, iA, k_eff)
                    _write_row!(scores, indices, qb, sB, iB, k_eff)
                end
            end
        end
    else
        _parallel_for(nq) do lo, hi
            ws = LutWorkspace(index.dim, index.bit_width)
            for qi in lo:hi
                s, ix = _search_one_ws!(index, view(queries, qi, :), k_eff,
                                        mask, ws)
                _write_row!(scores, indices, qi, s, ix, k_eff)
            end
        end
    end
    nothing
end

"""
    search(index, queries, k; mask = nothing, staged = false) -> (scores, indices)

Top-`k` nearest slots for each of the `nq × dim` `Float32` query rows.
Returns `nq × k_eff` matrices, `k_eff = min(k, length(index))`, sorted
by descending score within each row.

`mask`, when given, is a `Bool` vector with one entry per slot: only
`true` slots contribute, and `k_eff = min(k, length(index), count(mask))`.
The index is asked for exactly `k_eff` results — there is no masked
over-fetch.

`staged = true` opts into the staged search on 4-bit indexes with at
least 32,768 allowed slots: a sign-plane prefilter selects a shortlist
of `max(256, 20k)` (`max(256, 16k)` from `k = 64`) candidates — at most
1/128 of the allowed slots — and those candidates are rescored with the
exhaustive scan's exact arithmetic. Every returned score is
bit-identical to the exhaustive scan's score for that slot; the set of
returned slots is approximate, because a vector outside the shortlist
cannot come back. On embeddings with geometric structure it closely
tracks the exhaustive scan; on structureless data it may differ. It
falls back to the exhaustive scan for bit widths 2 and 3, below the size
threshold, or when the shortlist is too large a share of the index (large
`k`, or a mask leaving few allowed slots). `staged = false` (default) is
the exact exhaustive scan.
"""
function search(index::TurboQuantIndex, queries::AbstractMatrix{Float32}, k::Integer;
                mask::Union{Nothing,AbstractVector{Bool}} = nothing,
                staged::Bool = false)
    k >= 0 || throw(ArgumentError("k must be nonnegative, got $k"))
    dim = index.dim
    nq = size(queries, 1)
    if dim == 0
        return (Matrix{Float32}(undef, nq, 0), Matrix{Int}(undef, nq, 0))
    end
    size(queries, 2) == dim || throw(QueryBufferNotMultipleOfDim(size(queries, 2), dim))
    bad = _first_invalid_matrix(queries, dim)
    bad === nothing ||
        throw(InvalidQueryValue(bad.vector_index, bad.coord_index, bad.value))
    if index.n == 0
        mask !== nothing && length(mask) != 0 &&
            throw(MaskLengthMismatch(0, length(mask)))
        return (Matrix{Float32}(undef, nq, 0), Matrix{Int}(undef, nq, 0))
    end
    pmask = nothing
    n_allowed = index.n
    if mask !== nothing
        length(mask) == index.n ||
            throw(MaskLengthMismatch(index.n, length(mask)))
        pmask = pack_mask(mask)
        n_allowed = count(mask)
    end
    k_eff = min(Int(k), index.n, n_allowed)
    scores = Matrix{Float32}(undef, nq, k_eff)
    indices = Matrix{Int}(undef, nq, k_eff)
    k_eff == 0 && return (scores, indices)
    if staged && _staged_applies(index.bit_width, n_allowed, k_eff)
        _search_batch_staged!(index, queries, k_eff, pmask, scores, indices, nq)
    else
        _search_batch!(index, queries, k_eff, pmask, scores, indices, nq)
    end
    (scores, indices)
end

function search(index::TurboQuantIndex, queries::AbstractMatrix{Float32}, k::Integer,
                mask::AbstractVector{Bool}; staged::Bool = false)
    search(index, queries, k; mask = mask, staged = staged)
end

function search(index::TurboQuantIndex, queries::AbstractMatrix{<:Real}, k::Integer;
                mask::Union{Nothing,AbstractVector{Bool}} = nothing,
                staged::Bool = false)
    search(index, Float32.(queries), k; mask = mask, staged = staged)
end

"""Single-query convenience: returns `1 × k_eff` matrices."""
function search(index::TurboQuantIndex, q::AbstractVector{Float32}, k::Integer;
                mask::Union{Nothing,AbstractVector{Bool}} = nothing,
                staged::Bool = false)
    search(index, reshape(q, 1, :), k; mask = mask, staged = staged)
end

function search(index::TurboQuantIndex, q::AbstractVector{<:Real}, k::Integer;
                mask::Union{Nothing,AbstractVector{Bool}} = nothing,
                staged::Bool = false)
    search(index, reshape(Float32.(q), 1, :), k; mask = mask, staged = staged)
end
