# TurboVec.jl benchmarks vs other Julia ANN libraries

This folder compares TurboVec.jl against the main alternatives on one
fixed corpus and identical ground truth. It answers the practical
question — *faster and more memory-friendly than what?* — with numbers
instead of adjectives.

## What is compared

| Library | What it is | Included |
| --- | --- | --- |
| **TurboVec.jl** | data-oblivious 2/3/4-bit quantization, exhaustive SIMD scan | ✅ this package |
| **FAISS** (`faiss-cpu`, via Python) | industry reference: exact flat, HNSW, IVF+PQ | ✅ `faiss/bench_faiss.py` |
| **SimilaritySearch.jl** | pure-Julia navigable proximity graph (`SearchGraph`, HNSW family), tuned with `optimize_index!` | ✅ `run_similaritysearch.jl` |
| **NearestNeighborDescent.jl** | approximate kNN *graph construction* (NNDescent); external-query search is secondary | ✅ `run_nndescent.jl` |
| **Rayuela.jl** | product quantization (GPU-oriented) | ❌ unregistered and requires the retired `CuArrays`; it does not install on Julia 1.13 |
| **Faiss.jl** | Julia wrapper for FAISS | ❌ broken on Julia 1.13 (method-overwrite precompile error) and needs a Python FAISS; use the real FAISS via `faiss/bench_faiss.py` instead |

## How to run

```bash
julia bench/setup.jl --faiss          # bench env (+ Python venv for FAISS)
julia --project=bench bench/prep_data.jl   # corpus + exact ground truth
julia --project=bench bench/runall.jl      # every available adapter -> results/results.md
```

Sizes default to **50 000 × 128 unit vectors, 200 queries, k = 10** and
can be changed with `TV_BENCH_N`, `TV_BENCH_DIM`, `TV_BENCH_NQ`,
`TV_BENCH_K` (re-run `prep_data.jl` afterwards). `runall.jl` spawns one
process per library so namespaces and memory accounting stay clean, and
skips adapters whose packages are missing. Raw rows land in
`results/*.tsv`, the combined table in `results/results.md` (generated,
gitignored).

Fairness rules: identical corpus, queries and exact top-k for every
library; Julia adapters run with `-t 4`; FAISS is pinned to
`faiss.omp_set_num_threads(4)`; every search uses inner product on unit
vectors (cosine ranking); index size is the persisted size for TurboVec
and FAISS and `Base.summarysize` for the Julia structures (which include
the stored float32 vectors — TurboVec stores none).

## Measured results

i7-9800X (Skylake, 16 threads), Julia 1.13.1, faiss-cpu 1.15.1,
50 000 × 128 random unit vectors, 200 held-out queries, k = 10.
"Build" includes training/tuning; "Query" is per query, best of 5.

| Library | Config | Build (s) | Query (ms/q) | Recall@10 | Index size |
| --- | --- | --- | --- | --- | --- |
| FAISS | IndexFlatIP (exact) | 0.02 | 0.60 | 1.000 | 24.4 MiB |
| FAISS | HNSW M=32 efC=200 efS=64 | 13.1 | 0.14 | 0.594 | 37.4 MiB |
| FAISS | HNSW M=32 efC=200 efS=256 | 13.1 | 0.43 | 0.933 | 37.4 MiB |
| FAISS | IVF-PQ m=16 nprobe=64 | 1.4 | 0.06 | 0.166 | 1.4 MiB |
| FAISS | IVF-PQ m=32 nprobe=64 | 2.5 | 0.09 | 0.370 | 2.2 MiB |
| SimilaritySearch | SearchGraph bsize=64 | 57.5 | 0.15 | 0.445 | 56.6 MiB |
| SimilaritySearch | SearchGraph tuned (target 0.9) | 62.0 | 0.71 | 0.918 | 56.6 MiB |
| NearestNeighborDescent | default | 7.2 | 0.03 | 0.028 | 68.3 MiB |
| NearestNeighborDescent | tuned | 9.4 | 0.12 | 0.100 | 68.3 MiB |
| **TurboVec** | **4-bit raw** | **0.06** | **0.08** | **0.832** | **3.2 MiB** |
| TurboVec | 4-bit calibrated | 0.06 | 0.07 | 0.826 | 3.2 MiB |
| TurboVec | 3-bit raw | 0.05 | 0.09 | 0.716 | 3.2 MiB |
| TurboVec | 2-bit raw | 0.04 | 0.05 | 0.491 | 1.7 MiB |
| TurboVec | 2-bit calibrated | 0.04 | 0.06 | 0.484 | 1.7 MiB |

## What the numbers say

**Memory: yes, dramatically.** At 4-bit TurboVec is ~12× smaller than
FAISS HNSW and SimilaritySearch (3.2 MiB vs 37–57 MiB): it stores 0.5
bytes per coordinate and keeps no float32 copy. Only aggressive IVF-PQ
(m = 16, i.e. 0.125 bytes/coord) is smaller — and at nprobe = 64 it
reaches 0.17 recall against TurboVec 2-bit's 0.49 at 1.7 MiB.

**Build: no contest.** 0.04–0.06 s with no training and no graph
construction, versus 13 s (FAISS HNSW), 58 s (SearchGraph) and 1.4 s
even for PQ training. Adding vectors is O(n) encode; there is no rebuild
when the corpus grows.

**Query speed: at this size TurboVec is faster too**, ~5–9× faster per
query than the tuned graph indexes (0.08 ms vs 0.43–0.71 ms) at 4
threads. The reason is that the whole 4-bit index is 3.2 MiB — it fits
in cache, and the scan is branch-free SIMD, while graph search pays
random-access latency. The trade is recall: 0.83 vs 0.92–0.93 for the
tuned graph indexes.

**Where the others win:** graph indexes are sublinear, so their query
advantage grows with `n`; at 50k × 128 the scan is still cheaper, but
that crossover is not measured here (raise `TV_BENCH_N` to find it on
your corpus). They also reach higher recall when you spend the memory
and the build time, and PQ exists precisely to shrink a graph-style
index further. NNDescent is included for completeness: it builds a
good-enough kNN graph quickly, but its external-query search is weak on
this data (≤ 0.10 recall) and it is not a drop-in query index.

**Caveat:** random uniform unit vectors are a deliberately hard case
for both quantization and graphs. Real embeddings are lower-dimensional
in practice; every library's recall improves, and TurboVec's 4-bit
recall on realistic 768-dim embeddings is ~0.87 in the package README's
measurements. Treat the table as a shape of the trade-offs, not as
absolute recall numbers.

**One-line verdict:** TurboVec is not a faster ANN index in the
asymptotic sense — it is a *much* smaller, much cheaper-to-build,
training-free index whose exhaustive scan is fast enough to beat graph
search at small-to-moderate scale, at a recall cost you can tune with
the bit width.
