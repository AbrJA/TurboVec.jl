# Opt-in staged search: a sign-plane prefilter over 4-bit codes followed
# by an exact rescore of the shortlist. (The 2-bit widths are kept in
# `_staged_shortlist_len` for parity, but the gate keeps 2-bit on the
# exhaustive scan: measured there the two-stage rescore costs more than
# the sign scan saves.)
#
# The sign plane is one bit per coordinate — the top bit of each code —
# packed 8 dimensions per byte and blocked exactly like the code buffer
# (32-vector blocks, `dim ÷ 8` byte groups), so the existing nibble scan
# kernels score it with a 16-entry sign table. The sign scan keeps the
# best `shortlist_len(k, bits)` candidates, mirroring the measured widths
# of turbovec 1.1.2; those candidates are then rescored with the classic
# query tables and arithmetic, so every returned score is bit-identical
# to the exhaustive scan's score for that slot. Only the candidate set is
# approximate. Because the shortlist comparator is a total order
# (`score desc, slot asc`), the result does not depend on how the scan is
# split across workers.

"""
Shortlist size for the staged sign-plane prefilter, at the measured
widths of turbovec 1.1.2 (`planes_shortlist_len`): 2-bit keeps
`max(384, 16k)`; 4-bit keeps `max(256, 20k)` up to `k = 63` and
`max(256, 16k)` from `k = 64`.
"""
function _staged_shortlist_len(k::Int, bits::Int)
    if bits == 4
        return max(k >= 64 ? 16k : 20k, 256)
    end
    max(16k, 384)
end

"""Fewest allowed vectors at which the staged route takes effect."""
const PLANES_MIN_VECTORS = 32_768

# Whether `staged = true` uses the shortlist route for this search.
# 4-bit only: at 2 bits the sign scan saves only half the code bytes and
# the two-stage rescore costs more than that on the hosts measured, so
# 2-bit stays exhaustive. Requires at least PLANES_MIN_VECTORS allowed
# slots (below that the extra tables and rescore cost more than the scan
# they save) and a shortlist at most 1/128 of them: at larger k the
# shortlist rescans too many candidate blocks to beat the full scan.
function _staged_applies(bits::Int, n_allowed::Int, k::Int)
    bits == 4 || return false
    n_allowed >= PLANES_MIN_VECTORS || return false
    128 * _staged_shortlist_len(k, bits) < n_allowed
end

const _SIGN_PLANES_LOCK = ReentrantLock()

# Sign region for the index's current codes: one byte per 8 dims per
# vector (first dim in the top bit), blocked like the code buffer with
# `dim ÷ 8` byte groups.
function _build_sign_planes(index::TurboQuantIndex)
    dim = index.dim
    bits = index.bit_width
    n = index.n
    nsg = dim ÷ 8
    out = zeros(UInt8, n_blocks(n) * nsg * BLOCK)
    _parallel_for(n) do lo, hi
        buf = Vector{UInt8}(undef, dim)
        for vi in lo:hi
            v = vi - 1                   # 0-based lane
            extract_codes_lane!(buf, index.codes, v, dim, bits)
            b = v ÷ BLOCK
            l = v % BLOCK
            for gg in 0:(nsg - 1)
                byte = 0x00
                for k in 0:7
                    c = buf[8gg + k + 1]
                    byte |= UInt8((c >> (bits - 1)) & 0x1) << (7 - k)
                end
                out[(b * nsg + gg) * BLOCK + l + 1] = byte
            end
        end
    end
    out
end

# The sign region for the index's current codes, built once on the first
# staged search and dropped by every mutation.
function _sign_planes!(index::TurboQuantIndex)
    lock(_SIGN_PLANES_LOCK)
    try
        if index.sign_planes === nothing
            index.sign_planes = _build_sign_planes(index)
        end
        return index.sign_planes::Vector{UInt8}
    finally
        unlock(_SIGN_PLANES_LOCK)
    end
end

# Sign-plane query tables: the 16-entry nibble table over ±q sums,
# folded with the same TQ+ bias correction as the classic tables.
function _prepare_sign_lut!(table::Vector{UInt8}, comb::Vector{UInt8},
                            sc::LutScratch, q::Vector{Float32}, dim::Int,
                            bias_corr::Float32)
    nsg = dim ÷ 8
    scale, bias = build_sign_lut!(table, sc.vals, q, dim)
    if !uses_nibble_kernels()
        _build_comb!(comb, table, nsg)
    end
    PreparedLut(table, comb, scale, bias + bias_corr, nsg)
end

"""
Per-worker reusable buffers for the staged route: query working vectors,
LUT scratch and tables, the sign shortlist, candidate buffer and top-k
collector, all overwritten/reset per query. Must not be shared across
concurrent tasks.
"""
struct StagedWorkspace
    q::Vector{Float32}
    rot::Vector{Float32}
    scratch::LutScratch
    sign_table::Vector{UInt8}
    sign_comb::Vector{UInt8}
    table::Vector{UInt8}
    comb::Vector{UInt8}
    short::Shortlist
    cands::Vector{Int}
    out::Vector{Float32}
    topk::TopK
end

function StagedWorkspace(dim::Int, bits::Int, k::Int)
    ng = n_byte_groups(dim, bits)
    nsg = dim ÷ 8
    ncomb = uses_nibble_kernels() ? 0 : 256 * ng
    ncomb_sign = uses_nibble_kernels() ? 0 : 256 * nsg
    short_len = _staged_shortlist_len(k, bits)
    StagedWorkspace(Vector{Float32}(undef, dim), Vector{Float32}(undef, dim),
                    LutScratch(bits),
                    Vector{UInt8}(undef, 32 * nsg),
                    Vector{UInt8}(undef, ncomb_sign),
                    Vector{UInt8}(undef, 32 * ng),
                    Vector{UInt8}(undef, ncomb),
                    Shortlist(short_len),
                    Vector{Int}(undef, short_len),
                    Vector{Float32}(undef, 64),
                    TopK(k))
end

# Exact classic kernel scores for one 32-vector block into `out` (the
# same integer accumulation and f32 scale/bias arithmetic as the scan).
function _block_scores!(out::Vector{Float32}, prep::PreparedLut, ctx::ScanCtx,
                        b::Int)
    codes = ctx.codes
    table = prep.table
    ng = ctx.ng
    if HAS_AVX2 || HAS_AVX512BW
        GC.@preserve codes table out begin
            scan_block_avx2!(pointer(codes) + b * ng * BLOCK, pointer(table),
                             ng, prep.scale, prep.bias, pointer(out))
        end
    elseif HAS_NEON
        GC.@preserve codes table out begin
            scan_block_neon!(pointer(codes) + b * ng * BLOCK, pointer(table),
                             ng, prep.scale, prep.bias, pointer(out))
        end
    else
        comb = prep.comb
        scale = prep.scale
        bias = prep.bias
        base = b * ng * BLOCK
        @inbounds for l in 1:BLOCK
            acc = Int32(0)
            for g in 0:(ng - 1)
                byte = codes[base + g * BLOCK + l]
                acc += Int32(comb[g * 256 + Int(byte) + 1])
            end
            out[l] = scale * Float32(acc) + bias
        end
    end
    out
end

# Rescore `cands` (ascending, 0-based lanes) with the classic kernels,
# one block scan per block that holds a candidate, and insert them into
# `topk`. Scores are bit-identical to the exhaustive scan's.
function _rescore_candidates!(topk::TopK, prep::PreparedLut, ctx::ScanCtx,
                              cands::Vector{Int}, nc::Int, out::Vector{Float32})
    scales = ctx.scales
    n = ctx.n
    j = 1
    while j <= nc
        b = @inbounds cands[j] ÷ BLOCK
        _block_scores!(out, prep, ctx, b)
        while j <= nc && @inbounds(cands[j] ÷ BLOCK) == b
            lane = @inbounds cands[j]
            v = lane + 1
            @inbounds if v <= n
                insert_result!(topk, out[(lane % BLOCK) + 1] * scales[v], lane)
            end
            j += 1
        end
    end
    nothing
end

# Sign-plane centring constant for calibrated indexes (turbovec 1.1.2,
# SIGN_CENTRE): on corpora whose vectors share a common direction the raw
# sign estimate is dominated by that direction; pulling the sign query
# halfway toward the coordinates' centre restores ranking power.
const SIGN_CENTRE = 0.5f0

function _search_staged_one!(index::TurboQuantIndex, qrow::AbstractVector{Float32},
                             k::Int, block_parallel::Bool,
                             mask::Union{Nothing,Vector{UInt64}},
                             ws::Union{Nothing,StagedWorkspace} = nothing)
    dim = index.dim
    ws === nothing && (ws = StagedWorkspace(dim, index.bit_width, k))
    q = ws.q
    rot = ws.rot
    bias_corr = _rotate_query!(index, qrow, q, rot)
    qsign = q
    if !isempty(index.tqplus_shift)
        shift = index.tqplus_shift
        scale_tq = index.tqplus_scale
        @inbounds for d in 1:dim
            rot[d] = q[d] + (SIGN_CENTRE * shift[d]) / scale_tq[d]
        end
        qsign = rot
    end
    prep_sign = _prepare_sign_lut!(ws.sign_table, ws.sign_comb, ws.scratch,
                                   qsign, dim, bias_corr)
    planes = _sign_planes!(index)
    ctx_sign = ScanCtx(planes, index.scales, index.n, dim ÷ 8)
    _reset!(ws.short)
    short = _collect_scan!(ctx_sign, prep_sign, ws.short, block_parallel,
                           mask, ws.out)
    cands = ws.cands
    nc = short.size
    @inbounds for i in 1:nc
        cands[i] = short.indices[i]
    end
    # Rescore in slot order so ties at the top-k boundary resolve the way
    # the exhaustive scan resolves them.
    sort!(view(cands, 1:nc))
    prep = _lut_from_query!(index, q, ws.scratch, ws.table, ws.comb, bias_corr)
    ctx = ScanCtx(index)
    topk = ws.topk
    _reset!(topk)
    _rescore_candidates!(topk, prep, ctx, cands, nc, ws.out)
    sorted_results(topk)
end

function _search_batch_staged!(index::TurboQuantIndex, queries::AbstractMatrix{Float32},
                               k_eff::Int, mask::Union{Nothing,Vector{UInt64}},
                               scores::Matrix{Float32}, indices::Matrix{Int}, nq::Int)
    if nq == 1
        s1, ix1 = _search_staged_one!(index, view(queries, 1, :), k_eff, true,
                                      mask)
        _write_row!(scores, indices, 1, s1, ix1, k_eff)
    else
        _parallel_for(nq) do lo, hi
            ws = StagedWorkspace(index.dim, index.bit_width, k_eff)
            for qi in lo:hi
                s, ix = _search_staged_one!(index, view(queries, qi, :), k_eff,
                                            false, mask, ws)
                _write_row!(scores, indices, qi, s, ix, k_eff)
            end
        end
    end
    nothing
end
