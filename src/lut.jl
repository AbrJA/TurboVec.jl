# Per-query nibble lookup tables, a direct port of `build_query_lut`.
#
# Each byte group has two 16-entry sub-tables (high nibble first, low
# nibble second). Values are quantised to u8 with a shared per-sub-table
# minimum and a per-query scale, exactly as the Rust kernel does, so the
# integer sums reconstructed at score time match.
#
# The build is two-pass: the first pass finds the per-sub-table minima
# and the global span, the second pass recomputes each group's values in
# the same arithmetic order and quantises them. Recomputing instead of
# materialising a 32×ng scratch matrix keeps per-query allocation O(ng)
# bytes rather than O(32·ng) floats and is bit-identical.

@inline function round_half_away_f32(x::Float32)
    t = trunc(x)
    f = x - t
    t + Float32(Int(f >= 0.5f0) - Int(f <= -0.5f0))
end

# Reusable scratch for one LUT build; fully overwritten on every call.
struct LutScratch
    vals::Vector{Float32}   # 32: one byte group's two sub-tables
    prods::Matrix{Float32}  # cpn × 16 code products (3/4-bit)
end

function LutScratch(bits::Int)
    cpn = (8 ÷ bits) ÷ 2
    LutScratch(Vector{Float32}(undef, 32), Matrix{Float32}(undef, cpn, 16))
end

# The 2-bit sub-table: entry (a,b) is `q[d]*c[a] + q[d+1]*c[b]` formed as
# `(0.0 + q[d]*c[a]) + q[d+1]*c[b]`. Min/max come from the addends'
# minima/maxima (f32 addition is monotone in each operand).
@inline function _sub2!(vals::Vector{Float32}, base::Int,
                        q::AbstractVector{Float32}, d0::Int,
                        c4::NTuple{4,Float32})
    @inbounds begin
        pd = q[d0]
        pe = q[d0 + 1]
        pa0 = (0.0f0 + pd * c4[1], 0.0f0 + pd * c4[2],
               0.0f0 + pd * c4[3], 0.0f0 + pd * c4[4])
        pb = (pe * c4[1], pe * c4[2], pe * c4[3], pe * c4[4])
        for a in 1:4
            va = pa0[a]
            for b in 1:4
                vals[base + (a - 1) * 4 + (b - 1)] = va + pb[b]
            end
        end
        amn = min(pa0[1], pa0[2], pa0[3], pa0[4])
        amx = max(pa0[1], pa0[2], pa0[3], pa0[4])
        bmn = min(pb[1], pb[2], pb[3], pb[4])
        bmx = max(pb[1], pb[2], pb[3], pb[4])
        (amn + bmn, amx + bmx)
    end
end

# Fill `vals[1:32]` with byte group `g`'s two 16-entry sub-table values
# (sub-table 1 at 1:16, sub-table 2 at 17:32) and return
# `(lo_min, lo_max, hi_min, hi_max)`.
@inline function _group_values!(vals::Vector{Float32},
                                q_rot_row::AbstractVector{Float32},
                                centroids::Vector{Float32}, ::Val{BITS},
                                g::Int, c4::NTuple{4,Float32}, cpn::Int,
                                code_mask::Int,
                                prods::Matrix{Float32}) where {BITS}
    ds = g * (8 ÷ BITS)
    if BITS == 2
        lo_min, lo_max = _sub2!(vals, 1, q_rot_row, ds + 1, c4)
        hi_min, hi_max = _sub2!(vals, 17, q_rot_row, ds + 3, c4)
        return (lo_min, lo_max, hi_min, hi_max)
    end
    # first sub-table: coords ds .. ds+cpn-1
    @inbounds for c in 0:(cpn - 1)
        qq = q_rot_row[ds + c + 1]
        for code in 0:((1 << BITS) - 1)
            prods[c + 1, code + 1] = qq * centroids[code + 1]
        end
    end
    lo_min = typemax(Float32)
    lo_max = -typemax(Float32)
    @inbounds for nib in 0:15
        s = 0.0f0
        for c in 0:(cpn - 1)
            sh = (cpn - 1 - c) * BITS
            code = (nib >> sh) & code_mask
            s += prods[c + 1, code + 1]
        end
        vals[1 + nib] = s
        s < lo_min && (lo_min = s)
        s > lo_max && (lo_max = s)
    end
    # second sub-table: coords ds+cpn ..
    @inbounds for c in 0:(cpn - 1)
        qq = q_rot_row[ds + cpn + c + 1]
        for code in 0:((1 << BITS) - 1)
            prods[c + 1, code + 1] = qq * centroids[code + 1]
        end
    end
    hi_min = typemax(Float32)
    hi_max = -typemax(Float32)
    @inbounds for nib in 0:15
        s = 0.0f0
        for c in 0:(cpn - 1)
            sh = (cpn - 1 - c) * BITS
            code = (nib >> sh) & code_mask
            s += prods[c + 1, code + 1]
        end
        vals[17 + nib] = s
        s < hi_min && (hi_min = s)
        s > hi_max && (hi_max = s)
    end
    (lo_min, lo_max, hi_min, hi_max)
end

"""
    build_query_lut!(table, sc, q_rot_row, centroids, dim, Val(bits)) -> (scale, bias)

Fill the per-query nibble table `table` (32 entries per byte group) in
rotated (and TQ+-inverse-calibrated) query space and return the score
constants. `sc` holds caller-owned scratch, overwritten on every call.
The bit width is a `Val` type parameter so the group loops unroll.
"""
function build_query_lut!(table::Vector{UInt8}, sc::LutScratch,
                          q_rot_row::AbstractVector{Float32},
                          centroids::Vector{Float32}, dim::Int,
                          ::Val{BITS}) where {BITS}
    cpb = 8 ÷ BITS
    cpn = cpb ÷ 2
    ng = dim ÷ cpb
    code_mask = (1 << BITS) - 1
    vals = sc.vals
    prods = sc.prods

    max_span = 0.0f0
    bias = 0.0f0
    c4 = (centroids[1], centroids[2], centroids[3], centroids[4])
    for g in 0:(ng - 1)
        lo_min, lo_max, hi_min, hi_max = _group_values!(vals, q_rot_row,
                                                        centroids, Val(BITS), g,
                                                        c4, cpn, code_mask,
                                                        prods)
        bias += lo_min + hi_min
        ls = lo_max - lo_min
        hs = hi_max - hi_min
        ls > max_span && (max_span = ls)
        hs > max_span && (max_span = hs)
    end

    max_lut = 127.0f0
    scale = max_span > 0.0f0 ? max_span / max_lut : 1.0f0
    if scale >= floatmin(Float32)
        inv_scale = 1.0f0 / scale
    else
        scale = 1.0f0
        inv_scale = 1.0f0
    end

    for g in 0:(ng - 1)
        lo_min, _, hi_min, _ = _group_values!(vals, q_rot_row, centroids,
                                              Val(BITS), g, c4, cpn,
                                              code_mask, prods)
        @inbounds for sub in 0:1
            m = sub == 0 ? lo_min : hi_min
            for e in 0:15
                v = vals[sub * 16 + e + 1]
                r = round_half_away_f32((v - m) * inv_scale)
                isnan(r) && (r = 0.0f0)
                r = clamp(r, 0.0f0, max_lut)
                table[g * 32 + sub * 16 + e + 1] = UInt8(trunc(r))
            end
        end
    end

    (scale, bias)
end

# One 16-entry sign sub-table: entry `n` is the sum of ±q over the four
# coordinates, where bit 3 of `n` is the first coordinate's sign (+ on a
# set bit) down to bit 0 for the fourth.
@inline function _sign_sub!(vals::Vector{Float32}, base::Int,
                            q::AbstractVector{Float32}, d0::Int)
    lo_min = typemax(Float32)
    lo_max = -typemax(Float32)
    @inbounds for n in 0:15
        s = 0.0f0
        for k in 0:3
            bit = (n >> (3 - k)) & 1
            s += bit == 1 ? q[d0 + k] : -q[d0 + k]
        end
        vals[base + n] = s
        s < lo_min && (lo_min = s)
        s > lo_max && (lo_max = s)
    end
    (lo_min, lo_max)
end

"""
    build_sign_lut!(table, vals, q_rot_row, dim) -> (scale, bias)

Fill the sign-plane nibble table `table` (32 entries per 8-dimension
byte group) from the calibrated query `q_rot_row`, quantised to u8 with
the same shared-minimum / per-query-scale scheme as the classic LUT.
`vals` is a 32-element scratch buffer. The entry for a nibble is the sum
of the query coordinates with their code sign bits (+ on a set bit), an
estimate of the score used only to rank the staged shortlist.
"""
function build_sign_lut!(table::Vector{UInt8}, vals::Vector{Float32},
                         q::AbstractVector{Float32}, dim::Int)
    nsg = dim ÷ 8
    max_span = 0.0f0
    bias = 0.0f0
    for g in 0:(nsg - 1)
        d0 = 8g + 1
        lo_min, lo_max = _sign_sub!(vals, 1, q, d0)
        hi_min, hi_max = _sign_sub!(vals, 17, q, d0 + 4)
        bias += lo_min + hi_min
        ls = lo_max - lo_min
        hs = hi_max - hi_min
        ls > max_span && (max_span = ls)
        hs > max_span && (max_span = hs)
    end

    max_lut = 127.0f0
    scale = max_span > 0.0f0 ? max_span / max_lut : 1.0f0
    if scale >= floatmin(Float32)
        inv_scale = 1.0f0 / scale
    else
        scale = 1.0f0
        inv_scale = 1.0f0
    end

    for g in 0:(nsg - 1)
        d0 = 8g + 1
        lo_min, _ = _sign_sub!(vals, 1, q, d0)
        hi_min, _ = _sign_sub!(vals, 17, q, d0 + 4)
        @inbounds for sub in 0:1
            m = sub == 0 ? lo_min : hi_min
            for e in 0:15
                v = vals[sub * 16 + e + 1]
                r = round_half_away_f32((v - m) * inv_scale)
                isnan(r) && (r = 0.0f0)
                r = clamp(r, 0.0f0, max_lut)
                table[g * 32 + sub * 16 + e + 1] = UInt8(trunc(r))
            end
        end
    end

    (scale, bias)
end
