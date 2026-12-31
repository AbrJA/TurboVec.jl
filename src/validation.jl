# Value-level validation shared by every construction path.
#
# The bounds are physics, not policy: they are the largest values that
# cannot drive an overflow through the search path's per-coordinate
# division, bias dot product and score multiplication. The validators
# return `nothing` or a message so each caller raises its own error type
# (`InvalidParts` from `from_parts`, `InvalidFileFormat` from loaders)
# instead of one layer owning the other's errors.

"""Smallest TQ+ scale at `dim` that cannot drive a divided query to overflow."""
function min_tqplus_scale(dim::Int)
    Float32(max(dim, 1)) * MAX_INPUT_MAGNITUDE / floatmax(Float32) * 10.0f0
end

"""Largest TQ+ shift magnitude at `dim` whose bias dot product cannot overflow."""
function max_tqplus_shift(dim::Int)
    floatmax(Float32) / (Float32(max(dim, 1)) * MAX_INPUT_MAGNITUDE) / 10.0f0
end

"""Largest per-vector renormalization scale that cannot by itself overflow."""
const MAX_VECTOR_SCALE = 1.0f22

"""Values scanned per worker chunk by the parallel input validation."""
const VALIDATE_CHUNK = 64 * 1024

"""
    validation_parallelizes(len) -> Bool

True when validating `len` float values splits into more than one worker
chunk (`len > VALIDATE_CHUNK`). Mirrors the Rust crate's threshold so
callers that manage their own thread pools can gate on it.
"""
validation_parallelizes(len::Integer) = len > VALIDATE_CHUNK

"""Message for the first invalid per-vector scale, or `nothing`."""
function _scale_error(scales::AbstractVector{Float32})
    @inbounds for (i, s) in enumerate(scales)
        if !isfinite(s) || s < 0.0f0 || s > MAX_VECTOR_SCALE
            return "invalid per-vector scale at slot $i: $s " *
                   "(must be finite and in [0, $MAX_VECTOR_SCALE])"
        end
    end
    nothing
end

"""Message for the first invalid TQ+ `(shift, scale)` entry, or `nothing`."""
function _calibration_error(shift::AbstractVector{Float32},
                            scale::AbstractVector{Float32})
    cap = max_tqplus_shift(length(shift))
    @inbounds for (i, v) in enumerate(shift)
        if !isfinite(v) || abs(v) > cap
            return "invalid TQ+ shift at coord $i: $v " *
                   "(must be finite and |shift| <= $cap)"
        end
    end
    floor = min_tqplus_scale(length(scale))
    @inbounds for (i, v) in enumerate(scale)
        if !isfinite(v) || v < floor
            return "invalid TQ+ scale at coord $i: $v " *
                   "(must be finite and >= $floor)"
        end
    end
    nothing
end

# Lexicographically smallest invalid `(row, col, value)` over columns
# `dlo:dhi` of an `n × dim` column-major matrix, or
# `(typemax(Int), 0, 0.0f0)` when the range is clean.
function _first_invalid_columns(X::AbstractMatrix{Float32}, n::Int, dlo::Int, dhi::Int)
    best_i = typemax(Int)
    best_d = 0
    best_x = 0.0f0
    @inbounds for d in dlo:dhi
        for i in 1:min(n, best_i - 1)
            x = X[i, d]
            if !(abs(x) < MAX_INPUT_MAGNITUDE)
                best_i = i
                best_d = d
                best_x = x
                break
            end
        end
    end
    (best_i, best_d, best_x)
end

# First invalid coordinate of an `n × dim` matrix in **row-major**
# precedence (smallest row, then smallest column), scanning column-first
# so the inner loop walks contiguous memory. Equivalent to a row-major
# scan, without the cache-hostile `n`-element stride. Large inputs split
# into column chunks across workers and reduce by the same precedence.
function _first_invalid_matrix(X::AbstractMatrix{Float32}, dim::Int)
    n = size(X, 1)
    n == 0 && return nothing
    len = n * dim
    if validation_parallelizes(len) && Threads.nthreads() > 1 && dim > 1
        cols_per_chunk = max(fld(VALIDATE_CHUNK, n), 1)
        nchunks = cld(dim, cols_per_chunk)
        best_i = fill(typemax(Int), nchunks)
        best_d = zeros(Int, nchunks)
        best_x = zeros(Float32, nchunks)
        _parallel_for(nchunks) do clo, chi
            for c in (clo - 1):(chi - 1)
                dlo = c * cols_per_chunk + 1
                dhi = min(dlo + cols_per_chunk - 1, dim)
                ci, cd, cx = _first_invalid_columns(X, n, dlo, dhi)
                best_i[c + 1] = ci
                best_d[c + 1] = cd
                best_x[c + 1] = cx
            end
        end
        gi = typemax(Int)
        gd = 0
        gx = 0.0f0
        @inbounds for c in 1:nchunks
            i = best_i[c]
            d = best_d[c]
            if d != 0 && (i < gi || (i == gi && d < gd))
                gi = i
                gd = d
                gx = best_x[c]
            end
        end
        return gd == 0 ? nothing : (vector_index = gi, coord_index = gd, value = gx)
    end
    i, d, x = _first_invalid_columns(X, n, 1, dim)
    d == 0 ? nothing : (vector_index = i, coord_index = d, value = x)
end

# First invalid flat index in a buffer, or `0` when clean. Past one
# chunk the scan splits into fixed chunks and reduces by minimum index,
# so the result is identical to a left-to-right scan.
function _first_invalid_flat(values::AbstractVector{Float32}, max_magnitude::Float32)
    len = length(values)
    if validation_parallelizes(len) && Threads.nthreads() > 1
        nchunks = cld(len, VALIDATE_CHUNK)
        hits = zeros(Int, nchunks)
        _parallel_for(nchunks) do clo, chi
            for c in (clo - 1):(chi - 1)
                lo = c * VALIDATE_CHUNK + 1
                hi = min(lo + VALIDATE_CHUNK - 1, len)
                @inbounds for idx in lo:hi
                    if !(abs(values[idx]) < max_magnitude)
                        hits[c + 1] = idx
                        break
                    end
                end
            end
        end
        first_idx = 0
        @inbounds for h in hits
            if h != 0 && (first_idx == 0 || h < first_idx)
                first_idx = h
            end
        end
        return first_idx
    end
    @inbounds for (i, x) in enumerate(values)
        if !(abs(x) < max_magnitude)
            return i
        end
    end
    0
end

"""
    first_invalid_coord(values, dim; max_magnitude = 1e16)
        -> Union{Nothing, NamedTuple}

Scan a flat `n * dim` buffer for the first coordinate that is not finite
or has magnitude >= `max_magnitude`, and return
`(vector_index, coord_index, value)` with **1-based** indices, or
`nothing` when the input is clean. This is the predicate `add!` and
`search` enforce.
"""
function first_invalid_coord(values::AbstractVector{Float32}, dim::Integer;
                             max_magnitude::Float32 = MAX_INPUT_MAGNITUDE)
    dim > 0 || throw(ArgumentError("dim must be positive, got $dim"))
    length(values) % dim == 0 ||
        throw(ArgumentError("values length $(length(values)) is not a multiple of dim $dim"))
    i = _first_invalid_flat(values, max_magnitude)
    i == 0 && return nothing
    vi = (i - 1) ÷ dim + 1
    ci = (i - 1) % dim + 1
    (vector_index = vi, coord_index = ci, value = values[i])
end
