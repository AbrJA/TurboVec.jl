# Changelog

All notable changes to TurboVec.jl are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Because stored codes, scales,
calibration and rotation are part of the file format, any change to them is a
breaking change.

## [1.1.2] - 2026-12-31

### Changed
- Staged search reuses a per-worker `StagedWorkspace` (sign and classic
  LUT tables, scratch, shortlist, candidate buffer, out buffer and top-k
  collector): 100-query staged batch allocations at 768/4-bit drop from
  ~3.16 MB to ~760 KB at 16 threads; an 8-query batch at dim 64 is
  33.7 KB on one thread / 61.5 KB on four; single staged query 12 KB /
  28 KB. Results unchanged.
- `build_query_lut!` is specialised on `Val{bits}`: `prepare_lut`
  172 → 91 µs (4-bit, dim 768), 154 → 85 µs (3-bit), 47 → 41 µs (2-bit),
  which speeds single-query search and staged preparation. A `Val{bits}`
  variant of `quantize_scale_pack!` measured slower (4-bit 5.71 → 7.45
  µs/row) and was rejected.

## [1.1.1] - 2026-12-31

### Changed
- Batch search on AVX-512BW scores **four queries per code pass**
  (`scan_quad`, `src/simd.jl`): two blocks' codes are loaded once per
  group and shuffled against four queries' tables; per-lane u16
  accumulators flush every 256 groups into exact f32 integer totals
  (< 2^24) with the classic `scale * Float32(total) + bias` epilogue,
  so scores stay bit-identical to scalar. Measured (100k × 768, k = 64,
  nq = 100): 4-bit 2.23 → 1.65 ms/query single-threaded and 0.29 → 0.21
  at 16 threads; 2-bit 1.16 → 0.93 single-threaded and 0.15 → 0.12 at
  16 threads; 1536 × 50k 4-bit 1.75 ms/query single-threaded. Batch
  search is now within ~1.05–1.2× of Rust 1.1.2 at 16 threads on the
  i7-9800X (Rust runs its classic four-query AVX-512BW kernel there; no
  VNNI/VBMI, so its staged route is off).
- Performance tables and the optimization log refreshed against
  `turbovec 1.1.2` (`dev/bench2.jl` vs `dev/tvbench` on the same host).

### Fixed
- Staged-search docs now record that after the quad kernel `staged = true`
  is a single-query win (1.49 → 1.07 ms at 100k × 768, k = 10) and batch
  parity, rather than a batch win.

## [1.1.0] - 2026-12-31

Aligned with the Rust crate's 1.1.2 feature set (cross-validation pins
moved from `=1.0.0` to `=1.1.2`; the golden encode bytes and exhaustive
search results are unchanged).

### Added
- Opt-in staged search: `search(...; staged = true)` on 4-bit indexes
  with at least 32,768 allowed slots and a shortlist at most 1/128 of
  them scans a cached sign plane first for a shortlist (`max(256, 20k)`
  / `max(256, 16k)` from `k = 64`, the Rust 1.1.2 widths) and rescores
  it with the classic kernels. Returned scores are bit-identical to the
  exhaustive scan's; the returned set of slots is approximate. 100k ×
  768, `k = 10`, 16 threads: batch search 0.27 → 0.20 ms/query (single
  1.12 → 0.96 ms). Falls back to exhaustive for 2- and 3-bit, below the
  gate, or when the shortlist is too large a share of the index (2-bit
  staged measured slower than exhaustive and is gated off). `staged =
  false` (default) stays exhaustive. The sign-plane cache is invalidated
  by every mutation, and calibrated indexes use the Rust 1.1.2
  sign-query centring.
- `single_query_parallelizes_masked(n_vectors, mask = nothing)`: the
  masked single-query pool predicate; selective masks now stay on the
  calling thread (only blocks the mask leaves allowed are counted), as in
  Rust #554.
- `validation_parallelizes(len)`: whether input validation splits into
  worker chunks; large `add!`/`search` validation now runs in parallel
  chunks and reports the same first row-major invalid coordinate.

### Fixed
- The AVX2 scan kernels use only <=256-bit vector types and the AVX2
  two-query kernel accumulates directly in `i32` (no `u16` flush), so a
  host whose compiler target enables AVX-512 can no longer lower the
  AVX2 kernels to zmm/EVEX instructions (Julia applies native target
  features to `llvmcall` IR regardless of function attributes; this
  fixes an illegal-instruction crash on a CI runner).
- CI: the Documentation job sets up Julia again (a workflow bump had
  reverted the fix).

### Changed
- `dev/tvref` and `dev/tvbench` pin `turbovec = "=1.1.2"`; regenerated
  golden bytes are unchanged and `dev/validate.jl` reports `ALL OK`.
- `search` docstrings, guide and reference describe the staged route and
  the updated not-ported list (Rust 1.1's VNNI/i8mm kernels and
  vector-major/vm8 layouts, the v8 container and `sync` remain unported).

## [1.0.0] - 2026-12-31

### Added
- `haskey(index, id)` and the `delete!(index, id)` alias (returns the index,
  per Base convention) on `IdMapIndex`.
- `test/test_type_stability.jl`: `@inferred` guards over the public entry
  points and coarse `@allocated` ceilings for search, batch search, encode and
  serialization.
- `InvalidIdValue`: typed error for external ids that are negative or not
  representable as `UInt64`. Membership (`in`, `contains_id`), `is_addable` and
  `remove!` treat such ids as absent (`false`) instead of leaking
  `InexactError`.
- File-format integrity: a trailing CRC-32C checksum over the whole image and a
  bitwise check of the embedded codebook against the canonical codebook.
- Tests for truncated, corrupted, duplicate-id and non-canonical-codebook
  files, for validation error precedence, and for out-of-domain ids.
- Structural `==` for both index types and a two-line plain-text `show`.
- A documented thread-safety contract and a SemVer policy for the
  bit-exactness contracts (guide).
- Opt-in JET and JuliaFormatter test targets
  (`Pkg.test(; test_args = ["jet"])` / `["format"]`).
- `single_query_parallelizes(n_vectors)`: the rule behind the
  block-parallel single-query path, exported for tuning and bindings.
- `bench/` comparison harness against FAISS (flat, HNSW, IVF-PQ),
  SimilaritySearch.jl and NearestNeighborDescent.jl on one shared corpus
  with exact ground truth; the measured table and verdict live in
  `bench/README.md`.
- `dev/README.md` documenting the Rust cross-validation corpus, the
  Julia/Rust benchmark harnesses, the profiling experiments, and the
  Docker/QEMU recipe for aarch64 verification; a
  `workflow_dispatch`-only benchmark CI job.
- aarch64 NEON scan kernels (`tbl`-based single-block and two-query
  pair), bit-identical to the scalar kernel; Apple Silicon and ARM
  servers no longer run the scalar path.
- `write_index(path, index; fast = true)` and the same keyword on
  `write_idmap`: skips the fsyncs for regenerable cache files (the
  rename stays atomic) and warns about the power-loss trade-off.

### Changed
- **Breaking:** the persistence format is now v2 (`TVECJL\2\0` with a CRC-32C
  footer). v1 files are not readable (single-version format policy). The loader
  refuses `dim > MAX_DIM`, implausible vector counts, and oversized implied
  payloads before allocating.
- Atomic writes create an exclusive temporary file in the destination
  directory (no fixed `<path>.tmp` collisions), fsync the directory after the
  rename, and remove the temporary file on failure. New files are created with
  owner-only permissions (`0600`); writing into a missing directory raises
  `ArgumentError`.
- Search hot path: `build_query_lut` no longer allocates per byte group, the
  scalar fallback's 256-entry table is only built on CPUs without AVX2, and
  scan kernels take caller-provided output buffers.
- Input/query validation scans column-major while reporting the same first
  invalid coordinate; `calibrate!` reuses one sort buffer per worker task.
- `to_bytes` preallocates the exact serialized size.
- Precompile workload covers 3-bit, lazy, `from_parts`, and 768-dim paths.
- Validators report 1-based slot/coord indices, matching the rest of the
  error surface.
- AVX2 batch search now scores two queries per code pass (1.54x faster
  than two separate scans at 100k × 768 4-bit); AVX2-only hosts get the
  same pairing the AVX-512 path already had.
- `packed_codes` and the `from_parts` rebuild are multi-threaded.
- CI adds linux-aarch64, the frozen Rust cross-validation, a
  bounds/depwarn hardening run, JET static analysis, and a formatting
  check; `src`/`test` are now pinned to `.JuliaFormatter.toml`.
- Internal: the encode and scan kernels take `EncodeCtx`/`ScanCtx`
  context structs instead of 10–12 positional arguments (no arithmetic
  or API change).
- The CPU feature probe falls back to the scalar path on any probe
  failure instead of risking package load; docs/Project.toml gained a
  Julia compat entry.
- Search dispatches to NEON on aarch64; batch search pairs two queries
  per code pass on AVX2, AVX-512 and NEON alike. Verified bit-exact
  against the scalar kernel and the frozen Rust reference under aarch64
  emulation.
- Accessors that expose stored arrays (`scales`, `tqplus_shift`,
  `tqplus_scale`, `calibration`) return copies, and `codebook(bits, dim)`
  returns copies of the memoized arrays; mutating a returned array can no
  longer corrupt an index.
- Batch search reuses one LUT workspace per worker task, and the nibble
  LUT build is two-pass (recomputes group values instead of materialising
  a `32 × ng` scratch matrix): an 8-query batch at dim 768/4-bit drops
  from ~610 KB to ~41 KB single-threaded / ~139 KB at 4 threads, and a
  single query from ~73 KB to ~21 KB, with `prepare_lut` also faster
  (~205 → ~177 µs). `sorted_results` sorts concrete `(score, index)`
  pairs directly (2–3× faster for k ≥ 64).
- `swap_remove!` zeroes the orphaned tail lane when the code buffer does
  not shrink, so `==` and `to_bytes` are independent of mutation history.
- `codebook_for_write` returns the canonical codebook for committed
  indexes (including empty ones) and the file writer goes through it;
  lazy images carry no codebook bytes. `IdMapIndex` search validates
  `k >= 0` before the empty/lazy shortcuts.
- Worker-pool loops share the `_parallel_for` helper (runs inline on one
  thread); `_reencode_stored_rows!` dispatches the old-calibration branch
  through `Val{CAL}`. `uses_nibble_kernels()` is the single source of
  truth for the scan dispatch and the scalar comb-table skip (aarch64 no
  longer builds the unused comb table).
- `codebook_for_write` is wired into the file writer.

### Fixed
- Truncated files now raise `InvalidFileFormat` instead of a bare `EOFError`.
- The AVX-512 two-query kernel's odd-tail branch wrote query B's block through
  query A's output buffer (results were correct, but the aliasing was a
  copy/paste trap).
- Mutating a `codebook` result, a `calibration`/`scales` accessor, or any
  other shared internal array no longer poisons other indexes.
- Stale tail-lane bytes after `swap_remove!` no longer make structurally
  equal indexes compare unequal or produce history-dependent snapshots.
- `search(::IdMapIndex, …)` now rejects negative `k` uniformly, including
  on empty and lazy indexes.
- aarch64 hosts no longer allocate and fill the unused scalar comb table
  on every query.
- `JET`-flagged `Union{Nothing,Vector}` closure capture in the calibration
  re-encode path (now `Val`-dispatched).

## [0.1.0]

Initial port of the Rust `turbovec` crate: bit-exact encode, TQ+ calibration,
blocked SIMD scan with AVX2/AVX-512 kernels, `IdMapIndex`, and a Julia-native
persistence format.
