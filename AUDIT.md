# TurboVec.jl — Architecture & Production-Readiness Audit

Audited `2026-12-31`, at commit `12dfe5e` (Julia 1.13, `-t 8`).
Scope: `src/` (6 314 lines), `test/` (30 files, 1751 assertions), `Project.toml`,
CI, docs. Verified by running the full suite, `dev/validate.jl` (Rust
cross-validation), targeted `Base.return_types` / `code_warntype` probes,
`@allocated` measurements, and two adversarial behavioral reproductions.

---

## 1. Executive Verdict

**Rating: 8.5/10 — production-ready for its stated scope, with four
data-safety / portability fixes owed before a 1.0.**

> **Rust 1.1.2 follow-up:** the Rust reference advanced past the port's
> 1.0.0 base; the alignment (cross-validation pins, masked worker gate,
> parallel validation, opt-in staged search) is tracked in `PLAN.md`
> Phase E and `CHANGELOG.md` 1.1.0.
>
> **Resolution status (post-audit):** C1–C5, S1, and S3–S7 are implemented and
> verified; S2 was assessed and rejected on evidence (see §3). The plan and
> measurements live in `PLAN.md`; CHANGELOG 1.0.0 lists the user-visible
> changes.

This is not a typical "first version": it is a disciplined bit-exact port with
frozen golden corpora, three SIMD kernels fenced in by a scalar reference,
typed errors, CRC-32C-checked atomic persistence, a precompile workload, and
CI across 4 OS/arch combos plus JET/Aqua/formatter gates. Every hot path I
probed is type-stable; steady-state allocations are low (8 KB per single
query at dim 64; 28 KB per 512×64 `add!` batch).

- **Biggest architectural strength:** the *contract culture*. Bit-exactness
  is not asserted informally — it is pinned by tests (`test_rust_golden.jl`,
  `test_test_simd.jl`, `test_rotation_determinism.jl`,
  `test_codebook_determinism.jl`) and a frozen Rust corpus (`dev/out/`,
  `dev/validate.jl` → `ALL OK`). This is what makes the handwritten LLVM IR in
  `src/simd.jl` maintainable at all: any regression shows up as byte
  differences, not recall drift.
- **Biggest architectural weakness:** *shared mutable state behind public,
  read-only-by-convention accessors.* `scales`, `tqplus_shift`,
  `tqplus_scale`, `calibration()`, and `codebook()` all hand out live
  arrays; one user mutation silently corrupts one index or every index in the
  process. Julia has no `ReadOnly` array type, so "treat as read-only" is a
  docstring promise, not an invariant.

Idiomatic fit is strong: multiple dispatch everywhere, `Val{CAL}` compile-time
branches instead of runtime flags in the quantizer, light structs carrying only
state (`TopK`, `ScanCtx`, `EncodeCtx`), eager Base protocol integration
(`size`, `show`, `==`, `copy`, `empty!`, `in`, `iterate`, `keys`, `eltype`),
and no OOP-style hierarchies. The main deviations are deliberate port-fidelity
choices (19 typed exception structs mirroring the Rust error surface, some
API-parity no-ops like `prepare`/`is_packed_ready`) — all documented, all
defensible.

---

## 2. Critical Issues (Must Fix)

### C1. Public accessors return live internal arrays (`src/index.jl`)

`scales` (index.jl:296), `tqplus_shift` (:302), `tqplus_scale` (:308) and
`calibration` (:320) return the index's internal `Vector`s. Any user mutation
(`push!(scales(idx), 1f0)`, `scales(idx)[1] = -1f0`) breaks invariants the
scan kernels rely on (`length(scales) == n`, multiplicity `length % BLOCK`
of `codes`), and `calibration(idx)` lets you corrupt the committed TQ+ fit in
place. `blocked_codes` (copy) and `external_ids` (copy) got it right; these
four didn't.

Options, best first:

```julia
# A) Return copies. Accessors are cold paths; the arrays are tiny.
scales(index::TurboQuantIndex) = copy(index.scales)

# B) Keep zero-copy for power users, but make the safe path the exported one:
#    rename live accessors to _unsafe_ scales / …, export only copies.
```

Given `AGENTS.md` documents the live semantics deliberately, option A is the
smallest change that removes the hazard; the perf cost is nil because these
functions are not called in hot paths (search reads fields directly).

### C2. Memoized codebook is shared mutable state across all indices

`codebook(bits, dim)` (codebook.jl:164–188) returns the arrays *inside* the
memo dict, and `TurboQuantIndex(dim, bits)` (index.jl:45), `_commit_geometry!`
(:99), `from_parts` (:515) and `Base.copy` (:397) store them by reference.
Result: `codebook(2, 768).centroids[1] = 0.0f0` silently corrupts the
codebook of **every existing and future index with that geometry in the
session**, and all file images written afterwards. A single data-safety bug
with session-wide blast radius.

```julia
# Fix: memoize privately, hand out copies everywhere.
function codebook(bits::Int, dim::Int)
    # …validation as today…
    lock(CODEBOOK_LOCK)
    try
        src = get!(CODEBOOK_MEMO, (bits, dim)) do
            b, c = lloyd_max(bits, dim, 200, 1.0e-12)
            (boundaries = b, centroids = c)
        end
        (boundaries = copy(src.boundaries), centroids = copy(src.centroids))
    finally
        unlock(CODEBOOK_LOCK)
    end
end
```

The arrays are at most 16 `Float32`s — copies cost nothing, are made once per
index construction, and make every index self-contained. (`EncodeCtx` /
`_prepare_lut` then use the index-private copies, as they already do.)

### C3. aarch64 builds the scalar combined LUT it never reads (`src/search.jl:292`)

```julia
comb = (HAS_AVX512BW || HAS_AVX2) ? UInt8[] : _build_comb(lut.table, ng)
```

`HAS_NEON` is missing from the guard. On aarch64 the NEON kernels
(`_scan_blocks_neon!` / `_scan_two_neon!`) are selected, but every query still
allocates **and fills** a 256-entry-per-group combined table (≈ 98 KB per
query at dim 768/4-bit) that nothing reads. Pure waste on the platform where
the NEON work was just invested.

```julia
comb = (HAS_AVX512BW || HAS_AVX2 || HAS_NEON) ? UInt8[] : _build_comb(lut.table, ng)
```

Add a unit test that the branch condition matches the kernel selection logic
(e.g., extract both into a single `_uses_nibble_kernel()` predicate) so this
class of drift is pinned.

### C4. `swap_remove!` leaves stale tail bytes → `==` and files are history-dependent (`src/index.jl:549–562`)

`resize!` only shrinks `codes` when `n` crosses a 32-vector block boundary.
When it does not (n and n−1 share `n_blocks`), the removed/moved-out lane's
old bytes remain in the buffer beyond the new `n`. Consequences, reproduced
empirically in this audit:

- `a == b` is `false` for two indexes with the identical live vectors in the
  identical slot order, where `b` reached that state via `swap_remove!`
  (e.g. removing the last vector in a block) and `a` was built directly
  (index.jl:385–390 compares raw `codes`, including the stale tail lane).
- `to_bytes(a) != to_bytes(b)`: serialized images become mutation-history
  dependent, which breaks snapshot dedup and reproducibility guarantees.

```julia
# In swap_remove!, after the move, zero the orphaned tail lane when the
# buffer does not shrink:
if blocked_len(last, index.bit_width, index.dim) ==
   length(index.codes)          # no boundary crossed
    move_lane!  →  clear the moved-from lane instead of leaving it
    # simplest: after moving, fill the old lane's bytes with 0x00
    fill_lane!(index.codes, ng, last - 1, 0x00)
end
```

(Or: always canonicalize the tail block — zero all lanes `n+1 .. blockend` —
at the end of `swap_remove!`; that also keeps `==` stable after `empty!`-free
paths.) Add regression tests: the repro above must produce `a == b` and equal
`to_bytes`.

### C5. `k < 0` is only rejected by the populated-index path (`src/id_map.jl:230–241`)

`search(::IdMapIndex, …)` does no `k` validation of its own. On a populated
index the inner `search` throws `ArgumentError("k must be nonnegative")`; on
an empty or lazy index the same call silently returns 0-column matrices.
Same input, different contract depending on index state.

```julia
function search(index::IdMapIndex, queries::AbstractMatrix{Float32}, k::Integer; …)
    k >= 0 || throw(ArgumentError("k must be nonnegative, got $k"))
    # …rest unchanged…
end
```

Add tests: `@test_throws ArgumentError search(IdMapIndex(64, 4), Q, -1)` and
the same for `TurboQuantIndex` empty (already thrown, keep it).

---

## 3. Secondary Issues (Should Fix)

### S1. No type-stability or allocation regression tests

Zero occurrences of `@inferred` and `@allocated` in `test/` despite
"zero-allocation hot paths" being a stated pillar. I verified by hand that
`search`, `add!`, `_prepare_lut`, `quantize_scale_pack!`, `sorted_results`,
`codebook` all infer concrete return types today — but nothing prevents
regression. Add `test/test_type_stability.jl`:

```julia
@testset "inference" begin
    idx = TurboQuantIndex(64, 4); add!(idx, randn(Float32, 100, 64))
    @inferred search(idx, randn(Float32, 2, 64), 5)
    @inferred search(idx, randn(Float32, 2, 64), 5; mask = trues(100))
    @inferred add!(TurboQuantIndex(64, 4), randn(Float32, 8, 64))
    @inferred codebook(2, 768)
    @inferred packed_codes(idx)
    # …and an @allocated smoke ceiling (generous, to derail regressions only)
    @test (@allocated search(idx, randn(Float32, 64), 5)) < 100_000
end
```

### S2. PrecompileTools as a weak dep — assessed and rejected

The audit initially suggested moving `PrecompileTools` (Project.toml:7) to
`[weakdeps]` + `[extensions]` for zero runtime deps. **Empirically rejected:**
a fresh environment that only adds the package records the weakdep metadata
in its manifest but does not install `PrecompileTools`, so the extension
never loads and the precompile workload silently never runs — regressing the
first-call TTFX (`add!` ~0.2 s → ~1.6 s) that the workload exists to fix.
`PrecompileTools` is a tiny, standard Julia dependency; keeping it in `[deps]`
is the right trade-off. No change.

### S3. Sixfold duplication of the `@sync`/`@spawn` worker-pool pattern

`_parallel_ranges` is consumed identically in `encode.jl:152`,
`index.jl:171, 261, 441, 519`, `encode.jl:187` — always
`@sync for (lo, hi) in _parallel_ranges(n); Threads.@spawn f(lo, hi); end`.
Two improvements in one helper:

```julia
function _parallel_mapbody(n::Int, f)
    ranges = _parallel_ranges(n)
    nthreads() <= 1 && (foreach(r -> f(r...), ranges); return nothing)
    @sync for (lo, hi) in ranges
        Threads.@spawn f(lo, hi)
    end
    nothing
end
```

This removes a task spawn (and its closure capture) on single-threaded runs —
the common `julia` REPL default — and cuts ~40 lines of repeated ceremony.
Note the existing AGENTS.md invariant about never sharing boxed function-level
variables across tasks keeps holding: each call site passes its scratch
allocations *inside* `f`.

### S4. `Vector{TopK}(undef, nt)` then overwrite (`src/search.jl:340–343`)

```julia
results = Vector{TopK}(undef, nt)
for t in 1:nt
    results[t] = TopK(k)
    …
```

The `undef` allocation is immediately overwritten — the `TopK` constructor is
allocation-free (`TopK(k, Vec…, Vec…, 0, …)`), i.e. the undef vector caused
uninitialized-`TopK` slots to exist briefly and wasted nothing but intent.
Write `results = [TopK(k) for _ in 1:nt]`.

### S5. `codebook_for_write` is dead weight masquerading as API

Grepping the repo: `codebook_for_write` is exported, documented, and used
**only** by `test_api_parity.jl` and `docs/src/reference.md`. The real writer
(`_write_index_body`, io.jl:162) serializes `index.centroids` directly and the
loader re-checks against the canonical codebook. Its "zero placeholders for
empty indexes" semantics contradict what the writer actually emits. Either
wire it into the IO path (used by `_write_index_body`) or drop it before 1.0;
a public function that exists to satisfy a parity checklist is exactly the
"unnecessary complexity" this audit was asked to hunt. Same treatment for
`prepare`, `is_packed_ready`, `is_slots_ready` — they are honest one-liners
with clear parity docstrings, so they are *acceptable*, but `codebook_for_write`
is actively misleading.

### S6. Per-query LUT workspace is fully allocated per query

`_prepare_lut` allocates `fv` (32×ng floats), `mins`, `prods`, and the
32×ng-byte `table` for every query, never reused. At dim 768/4-bit that is
roughly 65 KB per query (49 KB `fv` + 12 KB `table` + copies) — the dominant
allocation in batch search. For batch workloads, per-worker scratch reuse
(allocate once per `_search_batch!`, pass down to `build_query_lut`) would cut
steady-state batch allocations by ~4×. This is optional polish — the measured
per-query cost is small vs. the 3.5 ms scan — but it is the *only* remaining
structural allocation on the hot path, so it belongs in a "next level" plan
rather than a bug list.

### S7. `sorted_results` closure in `sortperm` (`src/topk.jl:66–67`)

`sortperm(1:n, by = i -> (-scores[i], indices[i]))` runs a closure per
comparison. Fine for k ≤ thousands, but `sort!(collect(zip(scores, indices));
by = first)` pattern or a two-key `sortperm(view(scores, p1), rev=true, initialized)`…
measure before changing; the current form is clear and correct. Note as
"measure, then decide" — not a must-fix.

---

## 4. What is *already* right (do not regress)

- **Type stability is solid.** `search` → `Tuple{Matrix{Float32}, Matrix{Int}}`,
  `add!` → `TurboQuantIndex`, `_prepare_lut` → `PreparedLut`,
  `quantize_scale_pack!` → `Float32`, `sorted_results` → concrete tuple,
  `codebook` → `NamedTuple{boundaries, centroids}`. No `Union{}`/`Any` in hot
  `code_warntype` output. The structs are fully concrete (`Vector{UInt8}`,
  `Vector{Float32}`, `Int`); the only union field is
  `TurboQuantIndex.rotation::Union{Nothing,Rotation}` which is a state
  flag-for-lazy-sentinel, always narrowed via `index.rotation::Rotation`
  after `_commit_geometry!`.
- **Allocation discipline.** Single query at dim 64: 8 KB steady-state
  (12 KB at 40k vectors, block-parallel merged); 4-query batch: 34 KB
  (first call includes pair-kernel compilation); `add!` 512×64: 28 KB total.
  The `AGENTS.md` invariant against pre-transposing (`permutedims` measured
  3.8 µs/row vs 1.5 µs/row) is respected in `_encode_rows!`.
- **Kernel safety.** `GC.@preserve` around every `llvmcall` pointer
  extraction; SIMD kernels are headless (write into caller-owned `out`
  buffers) and the scalar kernel is the bit-canonical reference with tests
  covering odd/even geometries, flush boundaries (ng = 256/384/512), masks
  and tails. CPUID probe fails closed to scalar. NEON verified under QEMU
  *and* native `ubuntu-24.04-arm` CI.
- **File format.** Single version, magic + kind + CRC-32C footer, canonical
  codebook re-check on load, implied-size cap against malformed headers,
  fsync'd temp + atomic rename + dir fsync, `fast=true` opt-out with a
  warning. This is better than most published Julia packages.
- **Errors.** Typed, all `<: TurboVecError` (one catch covers the package),
  each with `showerror`; validation split cleanly into message-returning
  private functions (`_scale_error`, `_calibration_error`) that each caller
  wraps in its own error type — a correctly layered design (validation.jl:1–8).
- **Project hygiene.** One runtime dep, test-only extras pinned in compat,
  Julia 1.13 floor documented with rationale, Manifest gitignored, TagBot +
  CompatHelper + Codecov wired, formatter config committed.

---

## 5. Actionable Checklist (priority order)

**P0 — before 1.0 / registration (correctness + data safety)**

1. C1: hand out copies from `scales`/`tqplus_shift`/`tqplus_scale`/`calibration`
   (or rename live variants `unsafe_*`); update docstrings and the AGENTS.md note.
2. C2: make `codebook(bits, dim)` return copies of the memoized arrays
   (codebook.jl:173); tests: after `codebook(2,768).centroids[1] = 0f0`, a
   newly built index scores unchanged.
3. C4: zero orphaned tail bytes in `swap_remove!` (index.jl:549); tests:
   `swap_remove!` + re-`add!` yields `==` and byte-identical `to_bytes` vs.
   a fresh index (repro in §2 C4).
4. C3: add `HAS_NEON` to the comb-skip guard (search.jl:292); extract a
   `_kernels_use_nibble_tables()` predicate used by both the guard and
   `_scan_blocks!` so they cannot drift.
5. C5: validate `k >= 0` at the top of `search(::IdMapIndex, …)`.

**P1 — production hardening**

6. S1: add `test_type_stability.jl` (`@inferred` suite + coarse `@allocated`
   ceilings) and wire it into `runtests.jl`.
7. S2: move PrecompileTools to `[weakdeps]`/`[extensions]`; re-run TTFX smoke
   to confirm the workload still fires (cold first `add!`).
8. S3: introduce `_parallel_mapbody!` and migrate all six call sites; run the
   full suite plus a thread-safety-focused repeat of `test_concurrent_search.jl`.
9. S5: delete or wire in `codebook_for_write`; adjust `test_api_parity.jl` and
   `docs/src/reference.md`.
10. S4: `results = [TopK(k) for _ in 1:nt]`.

**P2 — next-level polish**

11. S6: per-worker LUT scratch reuse across batch queries; measure 4/8-query
    batch allocations before/after (target: ≤ ½ current).
12. S7: benchmark `sorted_results` variants for large k before choosing.
13. Optional API sugar: `getindex`/`haskey` on `IdMapIndex` (`index[id]` →
    slot), `Base.eltype(::Type{TurboQuantIndex})`; `Base.delete!` alias for
    `remove!`.
14. Registration path: registry PR, docs badge, Bump semver to 1.0.0 once
    P0 is in and `dev/validate.jl`, JET, Aqua, formatter, hardening run and
    the aarch64 CI job are green.

**Verification for every batch of changes (per AGENTS.md):**

```bash
julia --project=. -t 4 -e 'using Pkg; Pkg.test()'
julia --project=. -t 4 -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes","--depwarn=error"])'
julia --project=. -e 'using Pkg; Pkg.test(; test_args=["jet"])'
julia --project=. -e 'using Pkg; Pkg.test(; test_args=["format"])'
julia --project=. dev/validate.jl          # must print "ALL OK"
```
