# TurboQuantIndex: positional vector index, slots `1..n` not stable
# across `swap_remove!`. Port of `turbovec::TurboQuantIndex`.

mutable struct TurboQuantIndex
    dim::Int                    # 0 = lazy (uncommitted)
    bit_width::Int
    n::Int
    n_blocks::Int
    codes::Vector{UInt8}        # blocked layout, length == blocked_len(n, bits, dim)
    scales::Vector{Float32}
    tqplus_shift::Vector{Float32}
    tqplus_scale::Vector{Float32}
    rotation::Union{Nothing,Rotation}
    boundaries::Vector{Float32}
    centroids::Vector{Float32}
    sign_planes::Union{Nothing,Vector{UInt8}}  # staged-search sign cache
end

function _check_bit_width(bit_width::Integer)
    (2 <= bit_width <= 4) || throw(BitWidthOutOfRange(Int(bit_width)))
    Int(bit_width)
end

function _check_dim(dim::Integer)
    dim == 0 && throw(DimNotPositiveMultipleOf8(0))
    dim % 8 != 0 && throw(DimNotPositiveMultipleOf8(Int(dim)))
    dim > MAX_DIM && throw(DimTooLarge(Int(dim), MAX_DIM))
    Int(dim)
end

function _empty_index(dim::Int, bit_width::Int, boundaries::Vector{Float32},
                      centroids::Vector{Float32}, rotation::Union{Nothing,Rotation})
    TurboQuantIndex(dim, bit_width, 0, 0, UInt8[], Float32[], Float32[], Float32[],
                    rotation, boundaries, centroids, nothing)
end

"""
    TurboQuantIndex(dim, bit_width)

Construct an empty index with a known dimensionality. `bit_width` must
be 2, 3 or 4; `dim` must be a positive multiple of 8 (and <= 16384).
"""
function TurboQuantIndex(dim::Integer, bit_width::Integer)
    bw = _check_bit_width(bit_width)
    d = _check_dim(dim)
    boundaries, centroids = codebook(bw, d)
    _empty_index(d, bw, boundaries, centroids, Rotation(d))
end

"""
    TurboQuantIndex(bit_width)

Construct an empty index without committing to a dimensionality; the
dim is inferred and locked on the first `add!`.
"""
function TurboQuantIndex(bit_width::Integer)
    bw = _check_bit_width(bit_width)
    _empty_index(0, bw, Float32[], Float32[], nothing)
end

Base.length(index::TurboQuantIndex) = index.n
Base.isempty(index::TurboQuantIndex) = index.n == 0

"""The committed dimensionality, or `nothing` for a lazy index."""
dim_opt(index::TurboQuantIndex) = index.dim == 0 ? nothing : index.dim

"""Whether the index is lazy (no committed dim yet)."""
is_lazy(index::TurboQuantIndex) = index.dim == 0

"""`true` when a TQ+ per-coordinate calibration is committed."""
function calibration_state(index::TurboQuantIndex)
    isempty(index.tqplus_shift) ? :uncalibrated : :calibrated
end

"""Grow the blocked code buffer to cover `n` vectors, zeroing new bytes."""
function _grow_codes!(index::TurboQuantIndex, n::Int)
    need = blocked_len(n, index.bit_width, index.dim)
    old = length(index.codes)
    if need > old
        resize!(index.codes, need)
        fill!(view(index.codes, (old + 1):need), 0x00)
    elseif need < old
        resize!(index.codes, need)
    end
    index.n_blocks = n_blocks(n)
    nothing
end

"""Scan for the first non-finite or over-magnitude coordinate."""
function _validate_input(X::AbstractMatrix{Float32}, dim::Int)
    bad = _first_invalid_matrix(X, dim)
    bad === nothing ||
        throw(InvalidInputValue(bad.vector_index, bad.coord_index, bad.value))
    nothing
end

function _commit_geometry!(index::TurboQuantIndex, dim::Int)
    if index.dim == 0
        d = _check_dim(dim)
        boundaries, centroids = codebook(index.bit_width, d)
        index.dim = d
        index.boundaries = boundaries
        index.centroids = centroids
        index.rotation = Rotation(d)
    elseif index.dim != dim
        throw(DimMismatch(index.dim, dim))
    end
    nothing
end

"""Encoding context under the index's committed calibration (identity if none)."""
function EncodeCtx(index::TurboQuantIndex)
    dim = index.dim
    calibrated = !isempty(index.tqplus_shift)
    shift = calibrated ? index.tqplus_shift : zeros(Float32, dim)
    scale_tq = calibrated ? index.tqplus_scale : ones(Float32, dim)
    EncodeCtx(shift, scale_tq, 1.0f0 ./ scale_tq, index.centroids,
              index.boundaries, index.bit_width, dim)
end

"""Encoding context under an explicit `(shift, scale)` pair."""
function EncodeCtx(index::TurboQuantIndex, shift::Vector{Float32},
                   scale_tq::Vector{Float32})
    EncodeCtx(shift, scale_tq, 1.0f0 ./ scale_tq, index.centroids,
              index.boundaries, index.bit_width, index.dim)
end

"""
    add!(index, vectors)

Add a batch of `n × dim` `Float32` vectors. An empty batch is a no-op.
"""
function add!(index::TurboQuantIndex, X::AbstractMatrix{Float32})
    dim = size(X, 2)
    dim == 0 && throw(ZeroDim())
    n = size(X, 1)
    if n == 0
        # An empty batch is a no-op: it neither commits a lazy dim nor
        # changes a committed one, but a mismatched committed dim is
        # still an error.
        index.dim != 0 && index.dim != dim && throw(DimMismatch(index.dim, dim))
        return index
    end
    _commit_geometry!(index, dim)
    _validate_input(X, dim)

    index.sign_planes = nothing
    old_n = index.n
    _grow_codes!(index, old_n + n)

    calibrated = !isempty(index.tqplus_shift)
    resize!(index.scales, old_n + n)

    # Rotate and quantize per row so the dim x n rotated matrix never
    # exists: each worker keeps its own row-sized buffers and feeds the
    # rotated row straight into the quantizer. Same per-row op order, so
    # the codes and scales are bit-identical to the two-pass version.
    rot = index.rotation::Rotation
    ctx = EncodeCtx(index)
    if calibrated
        _encode_rows!(index, X, old_n, n, rot, ctx, Val(true))
    else
        _encode_rows!(index, X, old_n, n, rot, ctx, Val(false))
    end
    index.n = old_n + n
    index
end

function _encode_rows!(index::TurboQuantIndex, X::AbstractMatrix{Float32},
                       old_n::Int, n::Int, rot::Rotation, ctx::EncodeCtx,
                       ::Val{CAL}) where {CAL}
    dim = ctx.dim
    _parallel_for(n) do lo, hi
        src = Vector{Float32}(undef, dim)
        scratch = Vector{Float32}(undef, dim)
        dst = Vector{Float32}(undef, dim)
        for i in lo:hi
            @inbounds for d in 1:dim
                src[d] = X[i, d]
            end
            nrm = simd_norm(src, dim)
            inv = nrm > MIN_INPUT_NORM ? 1.0f0 / nrm : 0.0f0
            apply_scaled_into!(rot, src, inv, dst, scratch)
            index.scales[old_n + i] = quantize_scale_pack!(index.codes,
                                                           old_n + i - 1, dst,
                                                           ctx, nrm, Val(CAL))
        end
    end
    nothing
end

add!(index::TurboQuantIndex, X::AbstractMatrix{<:Real}) = add!(index, Float32.(X))

"""Add a single vector (one row)."""
add!(index::TurboQuantIndex, x::AbstractVector{Float32}) = add!(index, reshape(x, 1, :))

function add!(index::TurboQuantIndex, x::AbstractVector{<:Real})
    add!(index, reshape(Float32.(x), 1, :))
end

"""
    calibrate!(index, sample)

Fit a TQ+ per-coordinate calibration from a `rows × dim` sample. On a
populated index every stored row is re-encoded under the new pair.
"""
function calibrate!(index::TurboQuantIndex, sample::AbstractMatrix{Float32})
    dim = size(sample, 2)
    if index.dim == 0
        dim == 0 && throw(ZeroDim())
        _check_dim(dim)
    else
        index.dim == dim || throw(DimMismatch(index.dim, dim))
    end
    nr = size(sample, 1)
    nr >= MIN_CALIBRATION_ROWS || throw(EmptyCalibrationSample(nr, MIN_CALIBRATION_ROWS))
    _validate_input(sample, dim)

    had_dim = index.dim != 0
    if !had_dim
        _commit_geometry!(index, dim)
    end
    rotation = index.rotation::Rotation
    rotated = Matrix{Float32}(undef, dim, nr)
    norms = Vector{Float32}(undef, nr)
    rotate_batch!(rotated, norms, sample, rotation)
    shift, scale_tq = compute_tqplus_calibration(rotated, nr, dim, index.centroids)

    if all(iszero, shift) && all(==(1.0f0), scale_tq)
        if !had_dim
            index.dim = 0
            index.boundaries = Float32[]
            index.centroids = Float32[]
            index.rotation = nothing
        end
        throw(DegenerateSample())
    end

    if index.n > 0
        index.sign_planes = nothing
        _reencode_stored_rows!(index, shift, scale_tq)
    end
    index.tqplus_shift = shift
    index.tqplus_scale = scale_tq
    index
end

function calibrate!(index::TurboQuantIndex, sample::AbstractMatrix{<:Real})
    calibrate!(index, Float32.(sample))
end

"""Re-encode every stored row under `new_shift`/`new_scale`."""
function _reencode_stored_rows!(index::TurboQuantIndex, new_shift::Vector{Float32},
                                new_scale::Vector{Float32})
    ctx = EncodeCtx(index, new_shift, new_scale)
    if isempty(index.tqplus_shift)
        _reencode_rows!(index, ctx, Float32[], Float32[], Val(false))
    else
        _reencode_rows!(index, ctx, index.tqplus_shift,
                        1.0f0 ./ index.tqplus_scale, Val(true))
    end
    nothing
end

function _reencode_rows!(index::TurboQuantIndex, ctx::EncodeCtx,
                         old_shift::Vector{Float32}, old_inv::Vector{Float32},
                         ::Val{CAL}) where {CAL}
    dim = index.dim
    bits = index.bit_width
    n = index.n
    _parallel_for(n) do lo, hi
        codes = Vector{UInt8}(undef, dim)
        recon = Vector{Float32}(undef, dim)
        for i in lo:hi
            extract_codes_lane!(codes, index.codes, i - 1, dim, bits)
            sumsq = 0.0
            @inbounds for d in 1:dim
                code = Int(codes[d])
                c = index.centroids[code + 1]
                x = CAL ? (c * old_inv[d] - old_shift[d]) : (c * 1.0f0 - 0.0f0)
                recon[d] = x
                xf = Float64(x)
                sumsq += xf * xf
            end
            norm = Float32(Float64(index.scales[i]) * sumsq)
            index.scales[i] = quantize_scale_pack!(index.codes, i - 1, recon,
                                                   ctx, norm, Val(true))
        end
    end
    nothing
end

"""Committed dimensionality; `0` for a lazy, uncommitted index."""
dim(index::TurboQuantIndex) = index.dim

"""Bits per coordinate (2, 3 or 4)."""
bit_width(index::TurboQuantIndex) = index.bit_width

"""Per-vector length-renormalization scales, one per slot (a copy)."""
scales(index::TurboQuantIndex) = copy(index.scales)

"""Committed TQ+ shift; empty when uncalibrated (a copy)."""
tqplus_shift(index::TurboQuantIndex) = copy(index.tqplus_shift)

"""Committed TQ+ scale; empty when uncalibrated (a copy)."""
tqplus_scale(index::TurboQuantIndex) = copy(index.tqplus_scale)

"""Whether a TQ+ calibration is committed (the idiomatic predicate form)."""
is_calibrated(index::TurboQuantIndex) = !isempty(index.tqplus_shift)

"""
    calibration(index) -> Union{Nothing, NamedTuple}

The committed TQ+ calibration as `(shift = …, scale = …)`, or `nothing`
when the index is uncalibrated. The vectors are copies.
"""
function calibration(index::TurboQuantIndex)
    is_calibrated(index) ?
    (shift = copy(index.tqplus_shift),
     scale = copy(index.tqplus_scale)) : nothing
end

"""No-op kept for API parity: this port has no search caches to warm."""
prepare(index::TurboQuantIndex) = index

"""
    is_packed_ready(index) -> Bool

Always `true`: this port keeps a single materialized code layout, so
there is no lazy packed/blocked duality to report on. Kept for API
parity with turbovec.
"""
is_packed_ready(index::TurboQuantIndex) = true

"""
    blocked_codes(index) -> Vector{UInt8}

The sequential blocked code bytes (32 vectors per block, one code byte
per lane per byte group) — the layout the scan reads and the file
stores. Empty for a lazy or empty index.
"""
function blocked_codes(index::TurboQuantIndex)
    (index.dim == 0 || index.n == 0) && return UInt8[]
    copy(index.codes)
end

# ── Base integration ───────────────────────────────────────────────────────

"""`size(index) == (length(index), dim(index))`."""
Base.size(index::TurboQuantIndex) = (index.n, index.dim)
Base.size(index::TurboQuantIndex, d::Integer) = d == 1 ? index.n : d == 2 ? index.dim : 1

function Base.show(io::IO, index::TurboQuantIndex)
    print(io, "TurboQuantIndex(")
    if index.dim == 0
        print(io, "lazy, $(index.bit_width)-bit, $(index.n) vectors)")
    else
        print(io, "$(index.dim) features, $(index.bit_width)-bit, ",
              "$(index.n) vectors, ",
              is_calibrated(index) ? "calibrated" : "uncalibrated", ")")
    end
end

function Base.show(io::IO, ::MIME"text/plain", index::TurboQuantIndex)
    print(io, "TurboQuantIndex: ")
    if index.dim == 0
        print(io, "lazy, $(index.bit_width)-bit, $(index.n) vectors")
    else
        print(io, "$(index.dim) features, $(index.bit_width)-bit, ",
              "$(index.n) vectors, ",
              is_calibrated(index) ? "calibrated" : "uncalibrated")
        print(io, "\n  codes: ", length(index.codes), " bytes")
    end
end

"""
    index == other

Structural equality: same committed geometry (`dim`, `bit_width`, `n`),
codes, scales and calibration. The rotation and codebook are canonical
for a `(dim, bit_width)` pair, so they are not compared.
"""
function Base.:(==)(a::TurboQuantIndex, b::TurboQuantIndex)
    a === b && return true
    a.dim == b.dim && a.bit_width == b.bit_width && a.n == b.n &&
        a.codes == b.codes && a.scales == b.scales &&
        a.tqplus_shift == b.tqplus_shift && a.tqplus_scale == b.tqplus_scale
end

"""Deep copy (codes, scales and calibration; geometry is immutable and shared)."""
function Base.copy(index::TurboQuantIndex)
    TurboQuantIndex(index.dim, index.bit_width, index.n, index.n_blocks,
                    copy(index.codes), copy(index.scales),
                    copy(index.tqplus_shift), copy(index.tqplus_scale),
                    index.rotation, index.boundaries, index.centroids,
                    index.sign_planes)
end

"""Drop every stored vector and the calibration; keep committed geometry."""
function Base.empty!(index::TurboQuantIndex)
    empty!(index.codes)
    empty!(index.scales)
    empty!(index.tqplus_shift)
    empty!(index.tqplus_scale)
    index.sign_planes = nothing
    index.n = 0
    index.n_blocks = 0
    index
end

"""
    codebook_for_write(index) -> (; boundaries, centroids)

The codebook arrays a file embeds. Committed indexes — populated or
empty — return the canonical Lloyd-Max codebook; a lazy index returns
correctly-sized zero placeholders (its image carries no codebook).
"""
function codebook_for_write(index::TurboQuantIndex)
    n_levels = 1 << index.bit_width
    index.dim == 0 &&
        return (boundaries = zeros(Float32, n_levels - 1),
                centroids = zeros(Float32, n_levels))
    codebook(index.bit_width, index.dim)
end

"""
    packed_codes(index) -> Vector{UInt8}

The canonical bit-plane encoding of every row: `bits * (dim ÷ 8)` bytes
per vector, plane `p`'s byte `c` holding bit `p` of the eight codes in
coordinate chunk `c` (most significant coordinate in bit 7). This is
the layout [`from_parts`](@ref) accepts.
"""
function packed_codes(index::TurboQuantIndex)
    dim = index.dim
    bits = index.bit_width
    (dim == 0 || index.n == 0) && return UInt8[]
    bpp = dim ÷ 8
    bytes_per_row = bits * bpp
    out = zeros(UInt8, bytes_per_row * index.n)
    _parallel_for(index.n) do lo, hi
        codes = Vector{UInt8}(undef, dim)
        for v in lo:hi
            extract_codes_lane!(codes, index.codes, v - 1, dim, bits)
            base = (v - 1) * bytes_per_row
            @inbounds for c in 0:(bpp - 1)
                for k in 0:7
                    code = codes[8c + k + 1]
                    for p in 0:(bits - 1)
                        out[base + p * bpp + c + 1] |= ((code >> p) & 0x1) << (7 - k)
                    end
                end
            end
        end
    end
    out
end

"""
    from_parts(dim, bit_width, n, packed_codes, scales, tqplus_shift, tqplus_scale)
        -> TurboQuantIndex

Rebuild an index from its raw parts, validating everything before
constructing: bit width, dim, part lengths, per-vector scale bounds, and
the TQ+ calibration bounds. An identity `(0, 1)` calibration pair is
canonicalized to the empty (uncalibrated) representation.
"""
function from_parts(dim::Integer, bit_width::Integer, n::Integer,
                    packed::AbstractVector{UInt8},
                    scales::AbstractVector{Float32},
                    tqplus_shift::AbstractVector{Float32} = Float32[],
                    tqplus_scale::AbstractVector{Float32} = Float32[])
    bits = _check_bit_width(bit_width)
    d = Int(dim)
    nn = Int(n)
    nn < 0 && throw(InvalidParts("n_vectors must be nonnegative, got $nn"))
    if d == 0
        if nn != 0 || !isempty(packed) || !isempty(scales) ||
           !isempty(tqplus_shift) || !isempty(tqplus_scale)
            throw(InvalidParts("a lazy (dim = 0) index must carry no rows, codes or calibration"))
        end
        return TurboQuantIndex(bits)
    end
    _check_dim(d)
    bytes_per_row = bits * (d ÷ 8)
    if length(packed) != nn * bytes_per_row
        throw(InvalidParts("packed codes length $(length(packed)) does not match n * bytes_per_row = $(nn * bytes_per_row)"))
    end
    length(scales) == nn ||
        throw(InvalidParts("scales length $(length(scales)) does not match n_vectors $nn"))
    has_shift = !isempty(tqplus_shift)
    has_scale = !isempty(tqplus_scale)
    has_shift != has_scale &&
        throw(InvalidParts("tqplus_shift and tqplus_scale must both be empty or both be length dim"))
    if has_shift
        length(tqplus_shift) == d ||
            throw(InvalidParts("tqplus_shift length must equal dim"))
        length(tqplus_scale) == d ||
            throw(InvalidParts("tqplus_scale length must equal dim"))
        msg = _calibration_error(tqplus_shift, tqplus_scale)
        msg === nothing || throw(InvalidParts(msg))
    end
    msg = _scale_error(scales)
    msg === nothing || throw(InvalidParts(msg))

    shift = has_shift ? Vector{Float32}(tqplus_shift) : Float32[]
    sc = has_scale ? Vector{Float32}(tqplus_scale) : Float32[]
    if has_shift && all(iszero, shift) && all(==(1.0f0), sc)
        shift = Float32[]
        sc = Float32[]
    end

    boundaries, centroids = codebook(bits, d)
    codes = zeros(UInt8, blocked_len(nn, bits, d))
    bpp = d ÷ 8
    _parallel_for(nn) do lo, hi
        buf = Vector{UInt8}(undef, d)
        for v in lo:hi
            base = (v - 1) * bytes_per_row
            @inbounds for c in 0:(bpp - 1)
                for k in 0:7
                    code = 0x00
                    for p in 0:(bits - 1)
                        bit = (packed[base + p * bpp + c + 1] >> (7 - k)) & 0x1
                        code |= bit << p
                    end
                    buf[8c + k + 1] = code
                end
            end
            write_codes_lane!(codes, v - 1, buf, d, bits)
        end
    end

    TurboQuantIndex(d, bits, nn, n_blocks(nn), codes, Vector{Float32}(scales),
                    shift, sc, Rotation(d), boundaries, centroids, nothing)
end

"""
    swap_remove!(index, slot) -> Int

Remove the vector at 1-based `slot` in O(1) by moving the last vector
into it. Returns the old index of the moved vector. Order is not
preserved.
"""
function swap_remove!(index::TurboQuantIndex, slot::Integer)
    (1 <= slot <= index.n) ||
        throw(BoundsError(index, slot))
    last = index.n
    index.sign_planes = nothing
    ng = n_byte_groups(index.dim, index.bit_width)
    if slot != last
        move_lane!(index.codes, ng, last - 1, slot - 1)
        index.scales[slot] = index.scales[last]
    end
    pop!(index.scales)
    index.n = last - 1
    index.n_blocks = n_blocks(index.n)
    oldlen = length(index.codes)
    resize!(index.codes, blocked_len(index.n, index.bit_width, index.dim))
    if length(index.codes) == oldlen
        # The block count did not drop, so the orphaned tail lane stayed
        # inside the buffer: zero it to keep codes canonical.
        zero_lane!(index.codes, ng, last - 1)
    end
    last
end
