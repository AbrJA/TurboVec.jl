# Shared corpus, ground truth and timing helpers for the benchmark
# adapters. Everything is deterministic: `prep_data.jl` writes the exact
# bytes every adapter (Julia or Python) reads, so all libraries see the
# same normalized vectors and the same exact top-k ground truth.
#
# Corpus layout on disk (little-endian Float32/Int64, row-major):
#   data/corpus.f32   n × dim
#   data/queries.f32  nq × dim
#   data/truth.i64    nq × k, 0-based corpus indices
#   data/meta.txt     "n dim nq k" on one line

using Printf
using Random
using TurboVec

const DATA_DIR = joinpath(@__DIR__, "data")
const RESULTS_DIR = joinpath(@__DIR__, "results")

# ── corpus generation (same xorshift stream as dev/bench2.jl) ──────────────

mutable struct _Rng
    x::UInt64
end

function _next_f32!(r::_Rng)
    x = r.x
    x ⊻= x << 13
    x ⊻= x >> 7
    x ⊻= x << 17
    r.x = x
    Float32(Float64(x) / Float64(typemax(UInt64))) - 0.5f0
end

"""`n × dim` Float32 matrix with unit rows (cosine == inner product)."""
function gen_corpus(n::Int, dim::Int, seed::UInt64)
    rng = _Rng(seed)
    X = Matrix{Float32}(undef, n, dim)
    for i in 1:n, d in 1:dim
        X[i, d] = _next_f32!(rng)
    end
    for i in 1:n
        nrm = sqrt(sum(abs2, view(X, i, :)))
        @inbounds for d in 1:dim
            X[i, d] /= nrm
        end
    end
    X
end

# ── exact ground truth ─────────────────────────────────────────────────────

"""Exact top-k corpus indices (1-based, `nq × k`) by inner product."""
function brute_topk(X::Matrix{Float32}, Q::Matrix{Float32}, k::Int)
    S = Q * transpose(X)              # BLAS, nq × n
    nq = size(Q, 1)
    idx = Matrix{Int}(undef, nq, k)
    for i in 1:nq
        idx[i, :] = partialsortperm(view(S, i, :), 1:k; rev = true)
    end
    idx
end

"""Mean recall@k between `nq × k` index matrices (any integer type)."""
function recall_at_k(approx::AbstractMatrix{<:Integer},
                     truth::AbstractMatrix{<:Integer})
    nq, k = size(truth)
    hits = 0
    for i in 1:nq
        hits += length(intersect(view(approx, i, :), view(truth, i, :)))
    end
    hits / (nq * k)
end

# ── data files ─────────────────────────────────────────────────────────────

function save_rowmajor(path::AbstractString, X::AbstractMatrix{Float32})
    open(path, "w") do io
        write(io, permutedims(X))     # row-major bytes for n × dim
    end
    nothing
end

function load_rowmajor(path::AbstractString, n::Int, dim::Int)
    raw = Vector{Float32}(undef, n * dim)
    open(path, "r") do io
        read!(io, raw)
    end
    permutedims(reshape(raw, dim, n))  # back to n × dim column-major
end

function save_truth(path::AbstractString, truth::AbstractMatrix{Int})
    open(path, "w") do io
        write(io, permutedims(Int64.(truth) .- 1))  # 0-based
    end
    nothing
end

function load_truth(path::AbstractString, nq::Int, k::Int)
    raw = Vector{Int64}(undef, nq * k)
    open(path, "r") do io
        read!(io, raw)
    end
    Int.(permutedims(reshape(raw, k, nq))) .+ 1
end

function load_meta()
    p = parse.(Int, split(read(joinpath(DATA_DIR, "meta.txt"), String)))
    (; n = p[1], dim = p[2], nq = p[3], k = p[4], nt = length(p) >= 5 ? p[5] : 0)
end

function load_benchmark()
    meta = load_meta()
    X = load_rowmajor(joinpath(DATA_DIR, "corpus.f32"), meta.n, meta.dim)
    Q = load_rowmajor(joinpath(DATA_DIR, "queries.f32"), meta.nq, meta.dim)
    truth = load_truth(joinpath(DATA_DIR, "truth.i64"), meta.nq, meta.k)
    tune_path = joinpath(DATA_DIR, "tune.f32")
    Qt = meta.nt > 0 && isfile(tune_path) ?
         load_rowmajor(tune_path, meta.nt, meta.dim) : nothing
    (; meta..., X, Q, truth, Qt)
end

# ── timing / formatting / result rows ──────────────────────────────────────

"""Best-of-`reps` wall time of `f()` after one warm-up call."""
function best_time(f; reps::Int = 5)
    f()
    best = Inf
    for _ in 1:reps
        best = min(best, @elapsed f())
    end
    best
end

function fmt_bytes(b::Real)
    b < 1024 && return @sprintf("%d B", b)
    b < 1024^2 && return @sprintf("%.1f KiB", b / 1024)
    b < 1024^3 && return @sprintf("%.1f MiB", b / 1024^2)
    @sprintf("%.2f GiB", b / 1024^3)
end

const TSV_HEADER = "library\tconfig\tbuild_s\tquery_ms\trecall\tindex_bytes\tnote"

"""Append one result row to a `results/<name>.tsv` file."""
function write_row(io::IO; library, config, build_s, query_ms, recall,
                   index_bytes, note = "")
    @printf(io, "%s\t%s\t%.4f\t%.5f\t%.4f\t%d\t%s\n",
            library, config, build_s, query_ms, recall, index_bytes, note)
    nothing
end

function tsv_path(name::AbstractString)
    mkpath(RESULTS_DIR)
    joinpath(RESULTS_DIR, name * ".tsv")
end
