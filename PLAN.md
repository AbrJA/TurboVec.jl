# TurboVec.jl — Next-Level Implementation Plan

Companion to `AUDIT.md` (same commit). This is the implementation playbook:
what to change, in what order, with exact touch points and verification
gates. Terms:

- **P0** — data-safety / correctness / portability; block 1.0.
- **P1** — hardening; do before claiming production parity.
- **P2** — polish and growth; after 1.0 or opportunistically.

**Status:** Phase 0 (C1–C5) landed in `b529db4..7a41c43`; Phase 1 (S1,
S3–S5) in `535f135`/`b9cc895`/`ddaec59` (S2 assessed and rejected below).
Phase 2 landed: S6 batch LUT workspace + two-pass LUT build (`e87c895`),
S7 tuple sort (`99639ab`), `haskey`/`delete!` sugar (`a30599d`), and local
1.0.0 release prep. Phase E (Rust 1.1.2 alignment) landed: cross-validation
pins moved to `turbovec = "=1.1.2"` with unchanged golden bytes; Rust #554
masked worker gate (`single_query_parallelizes_masked`); parallel input
validation (`validation_parallelizes`); opt-in staged search (`staged =
true`, `src/staged.jl`) with exact rescore and the 1.1.2 shortlist widths.
All verified with the full suite, bounds/depwarn hardening, JET, formatter,
Aqua, and `dev/validate.jl`. Remaining external step: push, confirm all CI
jobs green, register with General, then switch the README install line to
`Pkg.add("TurboVec")` (not done here because the package is not registered
yet).

Every batch ends with the full verification battery from `AGENTS.md`:

```bash
julia --project=. -t 4 -e 'using Pkg; Pkg.test()'
julia --project=. -t 4 -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes","--depwarn=error"])'
julia --project=. -e 'using Pkg; Pkg.test(; test_args=["jet"])'
julia --project=. -e 'using Pkg; Pkg.test(; test_args=["format"])'
julia --project=. dev/validate.jl          # must print "ALL OK"
```

For any `src/simd.jl` change additionally: `test/test_simd.jl` under
Docker+QEMU aarch64 (see `dev/README.md`).

---

## Phase 0 — Data safety (P0)

Goal: close the four mutation-hazard and portability bugs in `AUDIT.md §2`.
Expected diff: ~150 lines in src, ~120 in tests.

### 0.1 `codebook()` returns copies — C2

- `src/codebook.jl:173–188`: memoize privately; copy `boundaries`/`centroids`
  on handout (snippet in `AUDIT.md` C2).
- Callers already treat their arrays as private (they never mutate), so
  `TurboQuantIndex(dim,bits)` (index.jl:45), `_commit_geometry!` (:99),
  `from_parts` (:515), `_loaded_index` (io.jl) keep working unchanged —
  each index now owns its own copies.
- Tests (`test_codebook.jl`):
  ```julia
  c = codebook(2, 768)
  c.centroids[1] = 999.0f0            # must NOT poison the canonical value
  @test codebook(2, 768).centroids[1] != 999.0f0
  idx = TurboQuantIndex(768, 2)       # build still works, scores unchanged
  ```
- Gate: full battery + `dev/validate.jl`.

### 0.2 Read-only accessors — C1

- `src/index.jl:296–323`: `scales`, `tqplus_shift`, `tqplus_scale`,
  `calibration` return `copy(...)`. Update docstrings ("returns a copy").
  Keep `blocked_codes`/`external_ids` as-is for consistency.
- Propagate to `IdMapIndex` accessors (`src/id_map.jl:43–49`) — they delegate
  to the same functions, no change needed beyond docstrings.
- Grep internal callers for accidental re-copy costs: internal hot paths read
  fields directly (`ScanCtx`, `EncodeCtx`, `_reencode_stored_rows!`), so no
  internal hot path uses these accessors. Verify with `rg "scales\(" src/`.
- Tests (`test_index.jl`, `test_idmap.jl`):
  `v = scales(idx); v[1] = 0f0; @test scales(idx)[1] != 0f0`, same for
  `calibration(idx).shift`.
- Update `AGENTS.md` invariant list ("accessors return copies").

### 0.3 `swap_remove!` tail canonicalization — C4

- `src/index.jl:549–562`: after the lane move, when the code buffer does not
  shrink (same `n_blocks`), zero the moved-from lane
  (`fill!(view(codes, lane_begin:lane_begin+ng-1), 0x00)` using the same
  `byte_offset` arithmetic as `move_lane!`). Alternatively — cleaner — always
  zero the whole tail region `(n_new+1):(n_blocks*BLOCK)`.
- Tests (`test_swap_remove.jl`): same-block-count removal compared to a
  fresh index built in the resulting slot order (`==` and `to_bytes`
  equality), for both a mid-list removal and removing the last vector in a
  block; plus the block-boundary shrink case (n = 33 → 32).
- Gate: battery + `dev/validate.jl` (encode bytes untouched; only orphaned
  tail bytes change).

### 0.4 NEON comb-table waste — C3

- `src/search.jl:292`: `(HAS_AVX512BW || HAS_AVX2) → (HAS_AVX512BW ||
  HAS_AVX2 || HAS_NEON)`.
- Extract the predicate used by both the comb guard and `_scan_blocks!`
  (search.jl:248–262) into one internal function so the two cannot drift:
  ```julia
  @inline uses_nibble_kernels() = HAS_AVX512BW || HAS_AVX2 || HAS_NEON
  ```
- Test: in `test_simd.jl`, assert `TurboVec.HAS_NEON ==
  (TurboVec.uses_nibble_kernels() && !TurboVec.HAS_AVX512BW &&
  !TurboVec.HAS_AVX2)` on all hosts, and that `_prepare_lut` produces an
  empty `comb` whenever nibble kernels exist.
- Gate: battery (incl. native ARM CI — this is exactly the CI job that will
  turn green-faster).

### 0.5 `IdMapIndex.search` k validation — C5

- `src/id_map.jl:230`: hoist `k >= 0 || throw(ArgumentError(...))` above the
  lazy/empty early return (snippet in `AUDIT.md` C5).
- Tests (`test_idmap.jl`): `@test_throws ArgumentError search(IdMapIndex(64,4),
  Q, -1)` on an empty index.

---

## Phase 1 — Hardening (P1)

### 1.1 Inference & allocation regression tests — S1

New `test/test_type_stability.jl`, included after `test_interface.jl` in
`runtests.jl`:

- `@inferred` for: `search` (matrix, masked, single-vector), `add!`
  (matrix/vector, lazy + committed), `calibrate!`, `codebook`, `from_parts`,
  `packed_codes`, `blocked_codes`, `to_bytes`/`from_bytes`, `swap_remove!`,
  `add_with_ids!`, `remove!`, `search(::IdMapIndex)`.
- Coarse `@allocated` ceilings chosen 10× above today's measured values
  (single query dim 64: 8 KB → ceiling 100 KB; batch 4: 34 KB → ceiling
  300 KB — ceilings derail regressions, not micro-optimizations).
- Keep `@allocated` asserts inside `@testset` and generous; they run on CI
  with varying GC state.

### 1.2 PrecompileTools weakdep — S2 (assessed and rejected)

Verified empirically with a minimal weakdep package: `Pkg.develop` into a
fresh environment records only `[weakdeps]` metadata in the manifest; the
weak dependency is **not installed**, so the extension never loads and the
precompile workload would silently stop running for default users (first
`add!` regresses from ~0.2 s to ~1.6 s). Keep `PrecompileTools` in `[deps]`.

### 1.3 Single worker-pool helper — S3

- New `src/threading.jl` (or fold into `encode.jl` where `_parallel_ranges`
  lives): `_parallel_mapbody!(n::Int, f)` as in `AUDIT.md` S3, with the
  `nthreads() <= 1` direct-call fast path.
- Migrate the six call sites (`encode.jl:152,187`; `index.jl:171,261,441,519`)
  mechanically; each call site keeps allocating its scratch *inside* `f` per
  the existing boxed-variable invariant.
- Gate: battery + `test_concurrent_search.jl` repeated under `-t 16` once.

### 1.4 Kill the parity dead weight — S5

- Decide: wire `codebook_for_write` into `_write_index_body` (it would return
  the canonical codebook for any committed dim, incl. n = 0, replacing the
  raw `index.centroids` write — actually *better* than today) **or** delete it.
  Recommendation: **wire it in** — it makes the writer's contract explicit
  (always canonical bytes on disk, even for n = 0 committed indexes, which
  today write the real arrays via `index.centroids` anyway) and keeps the
  Rust-parity API. Either way, `test_api_parity.jl` updates accordingly and
  the docstring stops being wrong.
- `prepare` / `is_packed_ready` / `is_slots_ready`: keep (honest parity
  one-liners), but move them under a `@doc` "API parity" note.

### 1.5 `TopK` result vector construction — S4

- `src/search.jl:340`: `results = [TopK(k) for _ in 1:nt]`.

---

## Phase 2 — Next level

### 2.1 Batch LUT scratch reuse — S6 (measure first)

- Profile: `dev/profiling/searchprof.jl` exists — extend it to print
  per-query allocations at 768/4-bit for batch sizes 1/4/8.
- Implementation sketch: in `_search_batch!`, allocate one
  `Vector{Float32}(undef, 32*ng)` + `Matrix{Float32}(undef, 32, ng)` per
  worker; pass as scratch through `_prepare_lut` → `build_query_lut`; the
  `QueryLut.table` output goes to a per-worker preallocated `Vector{UInt8}`.
  (Requires care: `PreparedLut.table` is handed to `llvmcall` kernels inside
  the same task — scratch must not be shared across the pair/task boundary.)
- Target: batch allocations ≤ ½ current; verify with the Phase-1 ceilings.
- Rejected alternatives are already documented in `README` ("Optimization
  log") — add new negative results there, positive gains to the perf table.

### 2.2 Growth features (choose from `PROPOSALS.md`, all P2)

- Incremental `sync!` (PROPOSALS P1-1, demand-driven): a delta append with
  the same CRC-32C discipline; reuses `_write_atomic`. — not started.
- `haskey` and `delete!` on `IdMapIndex` — landed. `getindex` was considered
  and deliberately skipped: the only plausible return value is the internal
  slot, which is documented as an implementation detail and has no
  slot-consuming public API (leaking it would add complexity without a use).
- 4-bit VNNI/`vpermb` AVX-512 kernels (P2-1) — only with access to hardware;
  NEON remains byte-table based. — not started.
- Python bindings or a DB-adjacent wrapper — only on external demand. — not
  started.

### 2.1 outcomes (S6, landed)

- Dim 768 / 4-bit, k = 64: single query 72.8 KB → 20.6 KB; 8-query batch
  582 KB → 40.6 KB (1 thread) / 139 KB (4 threads); `prepare_lut`
  ~205 µs → ~177 µs. Guarded by an `@allocated` ceiling in
  `test/test_type_stability.jl`. S7 (`sorted_results` tuple sort): 3.1 → 1.2 µs
  at k = 64, 374 → 163 µs at k = 2000.

### 2.3 Release

- Cut `v1.0.0` after Phase 0 + 1 land and CI is green on all jobs
  (Ubuntu x64, Windows x64, macOS aarch64, linux-aarch64 arm, validate,
  jet, format, hardening, codecov).
- Registry PR to General with the weakdep-clean Project.toml; update README
  install instructions from `Pkg.add(url=…)` to `Pkg.add("TurboVec")`.
- SemVer policy already documented in `docs/src/guide.md` (PROPOSALS P0-12).

---

## Rollout order & dependency notes

1. Phase 0 is four independent, small PRs; land 0.1→0.4 in any order, 0.5 is
   a one-liner. Each re-runs the battery; `dev/validate.jl` guards the
   bit-exact contracts (esp. 0.3, which touches stored bytes at rest).
2. Phase 1.2 (weakdep) should land *before* any benchmark/bindings work to
   freeze the packaging surface.
3. Only `src/simd.jl` (0.4 predicate extraction) and `swap_remove!` (0.3)
   touch frozen kernel/layout contracts — keep them in separate PRs from the
   API-churn work so a regression bisects cleanly.
4. After Phase 0, `AGENTS.md` invariants need one edit: "accessors return
   copies" replaces "returns the index's live internal array".

## Definition of done for this plan

- `AUDIT.md` C1–C5 and S1–S5 resolved, S6/S7 measured and explicitly decided.
- `Pkg.test()` (all 4 variants) + `dev/validate.jl` + formatter/JET/Aqua
  green locally and on CI (incl. native aarch64).
- `v1.0.0` registered, README points at the registry, changelog updated.

---

## Phase E — Rust 1.1.2 alignment (audit follow-up)

The Rust checkout (`/home/ajaimes/Documents/GitHub/Rust/turbovec`) moved
from the port's 1.0.0 base to **1.1.2**: staged bit-plane search became
default at 2 and 4 bits (approximate ids, exact scores), the v8 container
stores planes, masked single-query splitting counts allowed blocks, and
2-bit/VNNI/i8mm kernels were added. Decisions and status:

* **Rust checkout**: local `main` kept intact; `rust-upstream` branch
  tracks `origin/main` (`c3b043b`, 1.1.2).
* **Cross-validation**: `dev/tvref` + `dev/tvbench` pins bumped to
  `=1.1.2`; regenerated `dev/out` is byte-identical and `dev/validate.jl`
  prints `ALL OK` on the classic path.
* **Ported (results-preserving)**: `single_query_parallelizes_masked`
  plus the allowed-blocks worker gate (#554); `validation_parallelizes`
  and chunked parallel validation; the staged shortlist sizes from 1.1.2.
* **Ported (opt-in)**: `search(...; staged = true)` — a sign-plane
  prefilter (`src/staged.jl`) using the existing nibble kernels, followed
  by block-kernel exact rescoring. Scores are bit-identical to the
  exhaustive scan; ids approximate; falls back below 32,768 allowed slots,
  at 3-bit, or when the shortlist cannot narrow. Default stays
  exhaustive (`staged = false`) to preserve the exactness contract.
  Divergences from Rust 1.1.2's staged path (documented in
  `docs/src/reference.md`): two stages (no intermediate low-plane
  ranking), 4-bit only (2-bit staged measured slower than exhaustive
  and is gated off), a shortlist cap (`128 * shortlist_len < n`), no
  AVX-512 VNNI/VBMI/GFNI or ARM dotprod/i8mm kernels (so no CPU-feature
  gate), and no planes persistence in the file format.
* **Not ported (deliberately)**: incremental `sync` (P1-1, own design
  deferred to a later cycle), v8 container / `convert` (single native
  format policy), VNNI/i8mm/GFNI kernels and vector-major/vm8 layouts,
  warning hooks / mask-skip telemetry, Python bindings.

Measured (i7-9800X, `-t 4`, k=10, 4-bit): staged vs exhaustive single
query 1.31 vs 2.13 ms at 100k × 768, 1.08 vs 1.31 ms at 65k × 768; the
gate avoids staged where it does not pay (small indexes, large k, small
dimension).

### Phase F — kernel work (landed)

Phase 0 baseline (i7-9800X, tvbench 1.1.2 vs bench2, k = 64, nq = 100):
Rust runs its classic four-query AVX-512BW kernel here (no VNNI/VBMI, so
staged is off); Julia pair kernel was ~1.5–1.6× slower (16t: 0.29 vs
0.18 ms/q 4-bit, 0.15 vs 0.10 2-bit; 1t: 2.23 vs 1.40, 1.16 vs 0.80).
Phase 1 added `scan_quad` (four queries × block pair on AVX-512BW, u16
accumulators flushed to exact f32 totals, classic epilogue): 16t 4-bit
0.21 vs Rust 0.18, 2-bit 0.12 vs 0.10; 1t 4-bit 1.65 vs 1.40, 2-bit 0.93
vs 0.80; 1536 × 50k 4-bit 1t 1.75 vs 1.47. Batch search is within
~1.05–1.2× of Rust; staged opt-in is now a single-query win (1.49 → 1.07
ms at k = 10) and batch parity. Phase G (landed): staged per-worker
`StagedWorkspace` (100-query staged batch 3.16 MB → 760 KB at 16 threads;
single 12/28 KB) and `Val{bits}` for `build_query_lut!` (`prepare_lut`
172 → 91 µs 4-bit, 154 → 85 µs 3-bit, 47 → 41 µs 2-bit); `Val{bits}` in
`quantize_scale_pack!` measured slower and was reverted. Next: optional
VNNI/i8mm kernels, `sync!`, planes persistence, registry.
