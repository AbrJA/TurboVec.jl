# Top-k collector: a size-k buffer with a linear rescan for the current
# minimum (the Rust `rescan_min` strategy; k is small, so the rescan wins
# over a heap).

mutable struct TopK
    k::Int
    scores::Vector{Float32}
    indices::Vector{Int}
    size::Int
    min_score::Float32
    min_pos::Int
end

function TopK(k::Int)
    TopK(k, Vector{Float32}(undef, k), Vector{Int}(undef, k), 0,
         -Inf32, 0)
end

@inline function rescan_min!(h::TopK)
    m = h.scores[1]
    mi = 1
    @inbounds for i in 2:h.size
        s = h.scores[i]
        if s < m
            m = s
            mi = i
        end
    end
    h.min_score = m
    h.min_pos = mi
    nothing
end

@inline function insert_result!(h::TopK, s::Float32, idx::Int)
    if h.size < h.k
        h.size += 1
        @inbounds h.scores[h.size] = s
        @inbounds h.indices[h.size] = idx
        if h.size == h.k
            rescan_min!(h)
        end
    elseif s > h.min_score
        @inbounds h.scores[h.min_pos] = s
        @inbounds h.indices[h.min_pos] = idx
        rescan_min!(h)
    end
    nothing
end

"""Merge `src` into `dst`, keeping the global top-k."""
function merge_topk!(dst::TopK, src::TopK)
    @inbounds for i in 1:src.size
        insert_result!(dst, src.scores[i], src.indices[i])
    end
    nothing
end

"""Results sorted by descending score (ties by ascending index)."""
function sorted_results(h::TopK)
    n = h.size
    pairs = Vector{Tuple{Float32,Int}}(undef, n)
    @inbounds for i in 1:n
        pairs[i] = (h.scores[i], h.indices[i])
    end
    sort!(pairs; by = x -> (-x[1], x[2]))
    scores = Vector{Float32}(undef, n)
    indices = Vector{Int}(undef, n)
    @inbounds for i in 1:n
        scores[i] = pairs[i][1]
        indices[i] = pairs[i][2]
    end
    (scores, indices)
end

# ── staged-search shortlist (min-heap) ────────────────────────────────────
#
# The sign plane ranks candidates approximately and keeps the best `cap`
# by `(score desc, index asc)`. A linear-rescan TopK is O(cap) per
# accepted candidate, too slow for a shortlist of a few thousand; this
# keeps the worst candidate at the root of a binary min-heap so an
# accepted candidate costs O(log cap). The total order makes the kept set
# independent of how the scan is partitioned across workers.

mutable struct Shortlist
    cap::Int
    scores::Vector{Float32}
    indices::Vector{Int}
    size::Int
end

function Shortlist(cap::Int)
    Shortlist(cap, Vector{Float32}(undef, cap), Vector{Int}(undef, cap), 0)
end

# `true` when candidate a is worse than candidate b: lower score, or the
# same score and a larger slot index.
@inline function _worse(sa::Float32, ia::Int, sb::Float32, ib::Int)
    sa < sb || (sa == sb && ia > ib)
end

@inline function _sift_up!(h::Shortlist, pos::Int)
    @inbounds while pos > 1
        parent = pos >> 1
        if _worse(h.scores[pos], h.indices[pos], h.scores[parent],
                  h.indices[parent])
            h.scores[pos], h.scores[parent] = h.scores[parent], h.scores[pos]
            h.indices[pos], h.indices[parent] = h.indices[parent], h.indices[pos]
            pos = parent
        else
            break
        end
    end
    nothing
end

@inline function _sift_down!(h::Shortlist, pos::Int)
    n = h.size
    @inbounds while true
        child = 2pos
        child > n && break
        right = child + 1
        if right <= n &&
           _worse(h.scores[right], h.indices[right], h.scores[child],
                  h.indices[child])
            child = right
        end
        if _worse(h.scores[child], h.indices[child], h.scores[pos],
                  h.indices[pos])
            h.scores[child], h.scores[pos] = h.scores[pos], h.scores[child]
            h.indices[child], h.indices[pos] = h.indices[pos], h.indices[child]
            pos = child
        else
            break
        end
    end
    nothing
end

"""Reset a collector for reuse; a later scan overwrites its entries."""
@inline function _reset!(h::TopK)
    h.size = 0
    h.min_score = -Inf32
    h.min_pos = 0
    nothing
end

@inline function _reset!(h::Shortlist)
    h.size = 0
    nothing
end

@inline function insert_result!(h::Shortlist, s::Float32, idx::Int)
    if h.size < h.cap
        h.size += 1
        pos = h.size
        @inbounds h.scores[pos] = s
        @inbounds h.indices[pos] = idx
        _sift_up!(h, pos)
    else
        # the root is the worst kept candidate
        @inbounds if s > h.scores[1] || (s == h.scores[1] && idx < h.indices[1])
            h.scores[1] = s
            h.indices[1] = idx
            _sift_down!(h, 1)
        end
    end
    nothing
end

"""Merge `src` into `dst`, keeping the global top-`cap` by score."""
function merge_shortlist!(dst::Shortlist, src::Shortlist)
    @inbounds for i in 1:src.size
        insert_result!(dst, src.scores[i], src.indices[i])
    end
    nothing
end

# Collector protocol shared by the scan workers: a fresh empty collector
# of the same kind, and a merge into the destination.
_collector_like(h::TopK) = TopK(h.k)
_collector_like(h::Shortlist) = Shortlist(h.cap)
_merge_collector!(dst::TopK, src::TopK) = merge_topk!(dst, src)
_merge_collector!(dst::Shortlist, src::Shortlist) = merge_shortlist!(dst, src)
