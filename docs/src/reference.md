# API reference

## Functions

| Function | Description |
| --- | --- |
| `TurboQuantIndex(dim, bits)` | Eager index (`bits ∈ {2,3,4}`, `dim` a positive multiple of 8) |
| `TurboQuantIndex(bits)` | Lazy index; dim inferred on first non-empty `add!` |
| `add!(index, X)` | Append `n × dim` `Float32` vectors |
| `search(index, Q, k; mask = nothing, staged = false)` | `k` nearest slots: `(scores, indices)` `nq × k_eff` (`staged = true` opts into the 4-bit sign-plane shortlist) |
| `calibrate!(index, sample)` | Fit TQ+ from a `rows × dim` sample; re-encodes stored rows |
| `calibration_state(index)` | `:uncalibrated` or `:calibrated` |
| `is_calibrated(index)` / `calibration(index)` | Predicate / `(; shift, scale)` or `nothing` |
| `codebook(bits, dim)` | Canonical Lloyd-Max codebook `(; boundaries, centroids)` |
| `swap_remove!(index, slot)` | O(1) positional removal (returns moved-from slot) |
| `IdMapIndex(dim, bits)` | Stable-id wrapper |
| `add_with_ids!(index, X, ids)` | Add with `UInt64` external ids |
| `search(index, Q, k; allowlist = ids, staged = false)` | Search restricted to external ids |
| `remove!(index, id)` | Remove by id, returns `Bool` |
| `contains_id(index, id)` | Id membership (`id in index`) |
| `write_index` / `load_index` | Persist / load `TurboQuantIndex` (path or `IO`) |
| `write_idmap` / `load_idmap` | Persist / load `IdMapIndex` (path or `IO`) |
| `to_bytes` / `from_bytes` | In-memory serialization, same layout as files |
| `serialized_len(index)` | Exact on-disk length, without serializing |
| `from_parts(dim, bits, n, packed, scales, shift, scale)` | Rebuild from validated raw parts |
| `packed_codes(index)` | Canonical bit-plane codes |
| `blocked_codes(index)` | Sequential blocked code bytes (the file payload) |
| `codebook_for_write(index)` | Codebook arrays a file embeds |
| `size(index)` / `size(index, d)`, `is_lazy`, `dim_opt`, `bit_width`, `scales`, `tqplus_shift`, `tqplus_scale` | Accessors (`size` is `(n, dim)`) |
| `is_packed_ready` / `is_slots_ready` | Layout-state probes (always `true` here) |
| `is_addable(index, ids)` | Whether an id batch is addable |
| `first_invalid_coord(values, dim)` | First invalid coordinate (1-based) |
| `single_query_parallelizes(n)` / `single_query_parallelizes_masked(n, mask)` | Single-query block-parallel gate (masked counts allowed blocks) |
| `validation_parallelizes(len)` | Whether input validation splits into worker chunks |
| `MIN_INPUT_NORM`, `MIN_CALIBRATION_ROWS`, `RECOMMENDED_CALIBRATION_ROWS` | Constants |
| `prepare(index)` | No-op; kept for API parity |

## Julia interface conventions

The port leans on Julia's own protocol rather than a bespoke API:

* **Collections**: `length`, `isempty`, `size(idx) == (n, dim)`, `copy`, `empty!`, and a
  compact `show`. `IdMapIndex` also supports `id in index`, `haskey(index, id)`,
  iteration (`for id in index`), `keys(index)` and the `delete!(index, id)` alias for
  `remove!` (which returns the index, per Base convention).
* **Booleans**: predicates are named `is*` — `is_calibrated`, `is_lazy`, `is_addable`,
  `is_packed_ready`, `is_slots_ready` — and multi-value returns are named tuples
  (`calibration(idx)`, `codebook(bits, dim)`).
* **Single vectors**: `add!(idx, x)`, `search(idx, q, k)` (returns `1 × k_eff` matrices) and
  `add_with_ids!(idx, x, id)` are overloads of the matrix forms.
* **Predicates and accessors**: `is_calibrated(idx)` and `calibration(idx)` (a `NamedTuple`
  or `nothing`) are the idiomatic spellings; `calibration_state(idx)` (a `Symbol`) is kept
  for parity. `dim(idx)` is available but **not exported** — `size(idx, 2)` is the Julia
  spelling, and `is_lazy(idx)` answers the uncommitted-dim question.
* **Ownership**: accessors that hand back stored arrays (`scales`, `tqplus_shift`,
  `tqplus_scale`, `calibration`, `codebook`) and the serializers
  (`blocked_codes`/`external_ids`/`packed_codes`) return copies — no accessor exposes live
  internal storage, so a caller cannot corrupt an index by mutating a returned array.
* **Errors**: Julia exceptions, all subtypes of `TurboVecError`, instead of `Result` values;
  validator messages distinguish malformed parts (`InvalidParts`) from malformed files
  (`InvalidFileFormat`).
* **Load time**: the only runtime dependency is PrecompileTools, used for a precompile
  workload over the common paths. A cached `using` is ~0.1 s and the first `add!` / `search`
  land in ~0.2 s / ~0 ms, against ~1.8 s / ~1.6 s without it (the `llvmcall` kernel code is
  cached in the package image too).

## Not ported from the Rust crate

* incremental `sync()` (the Rust v7/v8 delta journal and its crash-consistency protocol);
  this port writes whole snapshots atomically (`write`/`load`/`to_bytes`/`from_bytes` are
  all present);
* the `.tv`/`.tvim` v5–v8 readers and the `convert` tooling (this port has a single native
  format version);
* the Rust 1.1 staged search as the **default** (its approximate-id behaviour is opt-in
  here via `staged = true`, so the exhaustive scan stays the default contract),
  intermediate low-plane ranking stages, the AVX-512 VNNI/`vpermb`/GFNI and NEON
  SDOT/SMMLA/i8mm kernel families, and the vector-major / `vm8` / planes in-memory layouts
  those kernels read. AVX-512BW, AVX2 `vpshufb`, and aarch64 NEON `tbl` kernels are ported
  (`src/simd.jl`) with a bit-identical portable scalar fallback, and the opt-in staged route
  reuses them for its sign-plane scan (`src/staged.jl`). The port adds a
  four-query AVX-512BW batch kernel (`scan_quad`, no Rust equivalent), and
  computes the same integer sums and single `scale * Float32(total) + bias`
  epilogue as the scalar kernel (Rust 1.1.2's AVX2/AVX-512BW kernels flush
  into f32 with fmadd, which is where the ~1e-6 score difference comes from);
* warning hooks and the mask-skip telemetry counter;
* the `try_*` `Result` forms — Julia raises typed exceptions instead (the error surface is
  otherwise mirrored);
* the Python framework integrations (LangChain, LlamaIndex, Haystack, Agno);
* `add_2d`/`calibrate_2d`: the matrix API carries the dim, so the separate-dim forms are
  unnecessary.

## Docstrings

```@autodocs
Modules = [TurboVec]
```
