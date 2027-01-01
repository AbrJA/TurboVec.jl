# Validation & development

## Fidelity vs the Rust implementation

This port was validated against `turbovec` 1.1.2 on the same deterministic corpus:

* the ChaCha8 sign/permutation stream is **bit-identical**;
* the Lloyd–Max codebooks are **bit-identical** for every tested `(bits, dim)`;
* the packed code bytes are **bit-identical** (calibrated and uncalibrated, 2/3/4-bit);
* top-k result sets match 100% and aligned scores agree to ~1e-6 (the residual is the Rust
  SIMD kernels' integer accumulation vs this port's, not a coding difference).

Deliberate differences:

* the on-disk format is Julia-native rather than the Rust v6/v7 format;
* search quantizes the lookup tables to u8 exactly like Rust, but combines the two nibble
  lookups into one 256-entry integer table per byte group (mathematically the same integer
  sum);
* errors are Julia exceptions, so the `try_*` `Result` forms are not needed.

## Performance vs Rust turbovec

Identical deterministic corpora (uniform `[-0.5, 0.5]`), `nq = 100`, `k = 64`, same 16-core
Skylake-AVX512 host, best of 3 search rounds, encode warmed. `add` is a single bulk insert of
`n` vectors.

| shape | Rust 1t add | Julia 1t add | Rust 16t add | Julia 16t add |
| --- | --- | --- | --- | --- |
| 768 / 4-bit / 100k | 0.82 s | 1.36 s | 0.42 s | 0.20 s |
| 768 / 2-bit / 100k | 0.61 s | 0.93 s | 0.24 s | 0.14 s |
| 1536 / 4-bit / 50k | 0.84 s | 1.52 s | 0.41 s | 0.24 s |
| 1536 / 2-bit / 50k | 0.59 s | 1.12 s | 0.23 s | 0.17 s |

| shape | Rust 1t search | Julia 1t search | Rust 16t search | Julia 16t search |
| --- | --- | --- | --- | --- |
| 768 / 4-bit / 100k | 1.40 ms | 1.65 ms | 0.18 ms | 0.21 ms |
| 768 / 2-bit / 100k | 0.80 ms | 0.93 ms | 0.10 ms | 0.12 ms |
| 1536 / 4-bit / 50k | 1.47 ms | 1.75 ms | 0.21 ms | 0.23 ms |
| 1536 / 2-bit / 50k | 0.73 ms | 0.86 ms | 0.10 ms | 0.10 ms |

Search numbers are a 100-query batch; a single query (`nq = 1`) pays ~1.5 ms (768/4-bit)
because it cannot amortize code reads across queries. Batches are scored **four queries per
code pass on AVX-512BW** (two on AVX2/NEON) — the same 64 code bytes are shuffled against
the four queries' tables — which puts batch search within ~1.05–1.2x of Rust and
single-threaded within ~1.15–1.3x. On this Skylake-X host Rust 1.1.2 has no VNNI/VBMI, so
its staged route is disabled and its classic AVX-512BW four-query kernel is what runs.
Results are bit-identical to per-query searches, masked or not.

Run-to-run variance on this shared host is ±20%, so treat the ratios as approximate: encode
is ~1.6–1.7x slower single-threaded and faster at 16 threads on this host (Julia's worker
tasks scale encode better here). The Rust kernels are hand-tuned AVX-512/AVX2 kernels, while
this port runs a 64-lane AVX-512BW pair kernel, a four-query variant (`scan_quad`) and
single-block kernels (`src/simd.jl`) with an AVX2 single-block kernel and a portable
bit-identical scalar fallback, selected at runtime via `Base.llvmcall`. `llvmcall` is the
same lowering Rust's `std::arch` intrinsics use; the gather-based alternatives measured far
worse (LoopVectorization's `vindex` scan: 45.8 ms vs 19.5 ms scalar vs 3.4 ms kernel), and
SIMD.jl only exposes static shuffles and hardware gathers, which cannot express a runtime
`vpshufb` table lookup. Encode fuses rotation and quantization per row so the `dim × n`
rotated matrix never exists. The first version of this port was 10–20x slower on search;
the remaining gap is kernel micro-optimization and cache behavior, not algorithm.

## Optimization log

Accepted: the 32-vector blocked code layout with u8 nibble LUTs and integer accumulation;
AVX2 `vpshufb` and AVX-512BW pair kernels via `Base.llvmcall` with a bit-identical scalar
fallback; radix-8 block-Hadamard rotation; fused rotate+quantize per row (no `dim × n`
intermediate); and two queries per code pass (`scan_pair2`), which cut batch search ~1.6x.
**Four queries per code pass on AVX-512BW (`scan_quad`)**: pairs of blocks are loaded once
per group and shuffled against four queries' tables; per-lane u16 accumulators flush every
256 groups into exact f32 integer totals (totals stay below 2^24) and the classic
`scale * Float32(total) + bias` epilogue keeps scores bit-identical to scalar. Measured
(100k × 768, k = 64, nq = 100, best-of runs): 4-bit 2.23 → 1.65 ms/q single-threaded and
0.29 → 0.21 ms/q at 16 threads; 2-bit 1.16 → 0.93 single-threaded and 0.15 → 0.12 at 16
threads; 1536 × 50k 4-bit 1.75 ms/q single-threaded (Rust 1.47). Halves the code stream
per query on the batch path, which is bandwidth-bound at ~67–70 GB/s.
Opt-in staged search (`staged = true`, 4-bit): a sign-plane prefilter over the existing
nibble kernels, then exact block-kernel rescore of the shortlist (scores bit-identical,
ids approximate). After the quad kernel it is a win for single queries (100k × 768,
`k = 10`: 1.49 → 1.07 ms) and at parity for batches (0.21 ms/query; exhaustive quad
0.20–0.21). 2-bit staged measured slower than exhaustive with this two-stage rescore and
is gated off, as is any shortlist larger than 1/128 of the allowed slots (e.g. `k = 64` at
100k). The sign plane is cached on the index and dropped by every mutation.
Per-query LUT preparation now reuses one workspace per worker task and builds the table in
two passes (the second recomputes each group's values in the same arithmetic order instead
of materialising the `32 × ng` value matrix): an 8-query batch at dim 768/4-bit costs
~41 KB single-threaded (~139 KB at 4 threads) against ~610 KB before, a single query drops
from ~73 KB to ~21 KB, and `prepare_lut` itself is ~13% faster (no 49 KB round-trip).
`TopK` results are sorted as concrete `(score, index)` pairs (2–3× faster for k ≥ 64).
Staged search reuses a per-worker `StagedWorkspace` (sign/classic tables, shortlist,
candidates, out buffer, top-k): a 100-query staged batch at 768/4-bit drops from ~3.16 MB
to ~760 KB of allocations at 16 threads (8-query batch at dim 64: 33.7 KB on 1 thread,
61.5 KB on 4 threads; single staged query 12 KB / 28 KB). `build_query_lut!` is specialised
on `Val{bits}`: `prepare_lut` 172 → 91 µs (4-bit, dim 768), 154 → 85 µs (3-bit), 47 → 41 µs
(2-bit).

Measured and rejected, with the numbers that killed them (100k × 768 4-bit scan, 1 thread):

| idea | result |
| --- | --- |
| u16 low/high-byte accumulator trick (Rust-style, no widening) | exact, but 3.42 ms vs 3.35 ms — no gain |
| software prefetch 256 B / 512 B / 1 KiB ahead | 3.28 / 4.40 / 3.62 ms — ≤2% at best |
| Q=4 query blocking (first f32 prototype) | 3.03 ms/query vs 1.89 for Q=2 — register spills; later solved with u16 accumulators flushed to f32 totals (`scan_quad`) |
| `Val{bits}` in `quantize_scale_pack!` | 4-bit 5.71 → 7.45 µs/row (code bloat); kept only for `build_query_lut!` |
| full-matrix transpose before encode | `permutedims` 3.8–5.2 µs/row vs 1.3–1.8 µs/row saved |
| two-level 4-bit boundary scan | 4.6 vs 5.0 ns/coord ≈ 2% of encode |

SMT helps this latency-bound scan: `-t 16` (8 physical cores × 2 threads) beats `-t 8` on the
batch cells (768/4-bit: 0.34 vs 0.46 ms/query), so leave thread counts above the physical
core count.

## Development tooling

`dev/` holds the cross-validation and benchmark harnesses used to build this port (not part
of the package):

* `dev/tvref/` — Rust reference dumper; `cargo run --release` regenerates `dev/out/` from
  the published `turbovec = "=1.1.2"` crate.
* `dev/validate.jl` — compares this implementation with that reference: rotation streams,
  codebooks and packed codes bit-identical; 100% top-k set overlap; aligned scores within
  ~1e-6.
* `dev/tvbench/` + `dev/bench2.jl` — identical-corpus Rust and Julia benchmarks
  (`RAYON_NUM_THREADS=N` / `julia -t N`).
* `dev/profiling/` — the kernel and encode experiments from the optimization passes.

```bash
(cd dev/tvref && cargo run --release)      # regenerate reference data
julia --project=. dev/validate.jl          # bit-exactness check
```

## Testing

```bash
julia --project=. -t auto -e 'using Pkg; Pkg.test()'
```

The suite ports the applicable parts of turbovec's own suite — rotation golden bits,
codebook determinism, kernel correctness, query-scale invariance, concurrent search,
swap-remove, lazy init, filtering/allowlists, id-map semantics, state sequences, calibration
and its bounds, `from_parts`, bytes I/O, the full public surface (accessors, IO-generic entry
points, `serialized_len`, `is_addable`, the Base protocol) — plus recall against brute force.
Rust-generated golden fixtures pin the full encode pipeline (rotation → codebook →
quantization → bit packing) for 2/3/4-bit shapes, and the rotation/codebook goldens pin the
deterministic primitives. `Aqua` checks pass (no method ambiguities, undefined exports,
unbound type parameters, piracy, stale deps, or missing compat entries). Tests that pin SIMD
byte-layouts, v7 crash consistency, or the Rust on-disk format are not applicable to this
port.
