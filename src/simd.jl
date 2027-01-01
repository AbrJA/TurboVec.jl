# AVX2 scan kernel via `Base.llvmcall`.
#
# Scores one 32-vector block across all byte groups with `vpshufb`
# nibble-table lookups: each `vpshufb` resolves 32 code bytes (one per
# lane) at once, against a 16-entry u8 sub-table replicated into both
# 128-bit lanes. The integer sums (and the final f32 `scale*x + bias`)
# are exactly what the scalar kernel computes, so results are
# bit-identical; only the throughput differs.
#
# Runtime-gated on AVX2: on any other target the scalar path runs.
# The aarch64 NEON kernels at the bottom of this file follow the same
# integer-accumulation rules, so all three paths agree bit-for-bit.
#
# The AVX2 kernels use only <=256-bit LLVM vector types: Julia compiles
# llvmcall IR with the host's native target features (the IR's
# function attributes are not applied), so a 512-bit type here would be
# lowered to AVX-512 zmm instructions on an AVX-512 host and could fault
# on a host whose runtime AVX-512 state is unavailable.

const _PSHUFB_DECL = "declare <32 x i8> @llvm.x86.avx2.pshuf.b(<32 x i8>, <32 x i8>)"

const _BROADCAST_MASK = join(["i32 $i" for i in vcat(0:15, 0:15)], ", ")
const _LOWHALF_MASK = join(["i32 $i" for i in 0:15], ", ")
const _HIGHHALF_MASK = join(["i32 $i" for i in 16:31], ", ")
const _LO8_MASK = join(["i32 $i" for i in 0:7], ", ")
const _HI8_MASK = join(["i32 $i" for i in 8:15], ", ")

const SCAN_IR_AVX2 = """
$_PSHUFB_DECL
define void @scan_block(ptr %codes, ptr %lut, i64 %ng,
                        float %scale, float %bias, ptr %out) #0 {
entry:
  br label %loop

loop:
  %g = phi i64 [ 0, %entry ], [ %g.next, %loop ]
  %a0 = phi <8 x i32> [ zeroinitializer, %entry ], [ %a0.next, %loop ]
  %a1 = phi <8 x i32> [ zeroinitializer, %entry ], [ %a1.next, %loop ]
  %a2 = phi <8 x i32> [ zeroinitializer, %entry ], [ %a2.next, %loop ]
  %a3 = phi <8 x i32> [ zeroinitializer, %entry ], [ %a3.next, %loop ]
  %off = mul i64 %g, 32
  %cp = getelementptr i8, ptr %codes, i64 %off
  %tp = getelementptr i8, ptr %lut, i64 %off
  %tp2 = getelementptr i8, ptr %tp, i64 16
  %v = load <32 x i8>, ptr %cp, align 1
  %hi.idx = lshr <32 x i8> %v, splat (i8 4)
  %lo.idx = and <32 x i8> %v, splat (i8 15)
  %hraw = load <16 x i8>, ptr %tp, align 1
  %htab = shufflevector <16 x i8> %hraw, <16 x i8> poison, <32 x i32> <$_BROADCAST_MASK>
  %lraw = load <16 x i8>, ptr %tp2, align 1
  %ltab = shufflevector <16 x i8> %lraw, <16 x i8> poison, <32 x i32> <$_BROADCAST_MASK>
  %hil = call <32 x i8> @llvm.x86.avx2.pshuf.b(<32 x i8> %htab, <32 x i8> %hi.idx)
  %lol = call <32 x i8> @llvm.x86.avx2.pshuf.b(<32 x i8> %ltab, <32 x i8> %lo.idx)
  %sum = add <32 x i8> %hil, %lol
  %s0 = shufflevector <32 x i8> %sum, <32 x i8> poison, <16 x i32> <$_LOWHALF_MASK>
  %s1 = shufflevector <32 x i8> %sum, <32 x i8> poison, <16 x i32> <$_HIGHHALF_MASK>
  %q00 = shufflevector <16 x i8> %s0, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %q01 = shufflevector <16 x i8> %s0, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %q10 = shufflevector <16 x i8> %s1, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %q11 = shufflevector <16 x i8> %s1, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %w0 = zext <8 x i8> %q00 to <8 x i32>
  %w1 = zext <8 x i8> %q01 to <8 x i32>
  %w2 = zext <8 x i8> %q10 to <8 x i32>
  %w3 = zext <8 x i8> %q11 to <8 x i32>
  %a0.next = add <8 x i32> %a0, %w0
  %a1.next = add <8 x i32> %a1, %w1
  %a2.next = add <8 x i32> %a2, %w2
  %a3.next = add <8 x i32> %a3, %w3
  %g.next = add i64 %g, 1
  %done = icmp eq i64 %g.next, %ng
  br i1 %done, label %fin, label %loop

fin:
  %f0 = uitofp <8 x i32> %a0.next to <8 x float>
  %f1 = uitofp <8 x i32> %a1.next to <8 x float>
  %f2 = uitofp <8 x i32> %a2.next to <8 x float>
  %f3 = uitofp <8 x i32> %a3.next to <8 x float>
  %scv = insertelement <8 x float> poison, float %scale, i32 0
  %scv2 = shufflevector <8 x float> %scv, <8 x float> poison, <8 x i32> zeroinitializer
  %biv = insertelement <8 x float> poison, float %bias, i32 0
  %biv2 = shufflevector <8 x float> %biv, <8 x float> poison, <8 x i32> zeroinitializer
  %m0 = fmul <8 x float> %f0, %scv2
  %m1 = fmul <8 x float> %f1, %scv2
  %m2 = fmul <8 x float> %f2, %scv2
  %m3 = fmul <8 x float> %f3, %scv2
  %b0 = fadd <8 x float> %m0, %biv2
  %b1 = fadd <8 x float> %m1, %biv2
  %b2 = fadd <8 x float> %m2, %biv2
  %b3 = fadd <8 x float> %m3, %biv2
  store <8 x float> %b0, ptr %out, align 4
  %out1 = getelementptr float, ptr %out, i64 8
  store <8 x float> %b1, ptr %out1, align 4
  %out2 = getelementptr float, ptr %out, i64 16
  store <8 x float> %b2, ptr %out2, align 4
  %out3 = getelementptr float, ptr %out, i64 24
  store <8 x float> %b3, ptr %out3, align 4
  ret void
}

attributes #0 = { "target-cpu"="x86-64" "target-features"="+avx2" }
"""

function scan_block_avx2!(codes::Ptr{UInt8}, lut::Ptr{UInt8}, ng::Int,
                          scale::Float32, bias::Float32, out::Ptr{Float32})
    Base.llvmcall((SCAN_IR_AVX2, "scan_block"), Cvoid,
                  Tuple{Ptr{UInt8},Ptr{UInt8},Int,Float32,Float32,Ptr{Float32}},
                  codes, lut, ng, scale, bias, out)
    nothing
end

# Two queries per code pass on AVX2: one 32-code block per iteration is
# shuffled against both queries' nibble tables, so the panel of per-group
# indices is computed once and the codes are loaded once. Per-lane sums
# accumulate directly in i32 (max 254 per group, ng <= 8192, so the total
# fits), keeping the final integer totals and the single
# `scale * Float32(total) + bias` bit-identical to the scalar kernel.
# Query A's chain is emitted before query B's to keep the live register
# count low on hosts whose native target enables AVX-512: Julia compiles
# llvmcall IR with the host's target features, and excess pressure would
# draw in EVEX high registers for a kernel named for AVX2.
const SCAN_PAIR2_IR_AVX2 = """
$_PSHUFB_DECL
define void @scan_pair2(ptr %codes, ptr %la, ptr %lb, i64 %ng,
                        float %sa, float %ba, float %sb, float %bb,
                        ptr %oa, ptr %ob) #0 {
entry:
  br label %loop

loop:
  %g = phi i64 [ 0, %entry ], [ %g.next, %loop ]
  %A0l = phi <8 x i32> [ zeroinitializer, %entry ], [ %A0ln, %loop ]
  %A0h = phi <8 x i32> [ zeroinitializer, %entry ], [ %A0hn, %loop ]
  %A1l = phi <8 x i32> [ zeroinitializer, %entry ], [ %A1ln, %loop ]
  %A1h = phi <8 x i32> [ zeroinitializer, %entry ], [ %A1hn, %loop ]
  %B0l = phi <8 x i32> [ zeroinitializer, %entry ], [ %B0ln, %loop ]
  %B0h = phi <8 x i32> [ zeroinitializer, %entry ], [ %B0hn, %loop ]
  %B1l = phi <8 x i32> [ zeroinitializer, %entry ], [ %B1ln, %loop ]
  %B1h = phi <8 x i32> [ zeroinitializer, %entry ], [ %B1hn, %loop ]
  %off = mul i64 %g, 32
  %cp = getelementptr i8, ptr %codes, i64 %off
  %ta = getelementptr i8, ptr %la, i64 %off
  %ta2 = getelementptr i8, ptr %ta, i64 16
  %tb = getelementptr i8, ptr %lb, i64 %off
  %tb2 = getelementptr i8, ptr %tb, i64 16
  %v = load <32 x i8>, ptr %cp, align 1
  %hi.idx = lshr <32 x i8> %v, splat (i8 4)
  %lo.idx = and <32 x i8> %v, splat (i8 15)
  %har = load <16 x i8>, ptr %ta, align 1
  %hat = shufflevector <16 x i8> %har, <16 x i8> poison, <32 x i32> <$_BROADCAST_MASK>
  %lar = load <16 x i8>, ptr %ta2, align 1
  %lat = shufflevector <16 x i8> %lar, <16 x i8> poison, <32 x i32> <$_BROADCAST_MASK>
  %hhA = call <32 x i8> @llvm.x86.avx2.pshuf.b(<32 x i8> %hat, <32 x i8> %hi.idx)
  %llA = call <32 x i8> @llvm.x86.avx2.pshuf.b(<32 x i8> %lat, <32 x i8> %lo.idx)
  %sA = add <32 x i8> %hhA, %llA
  %sA0 = shufflevector <32 x i8> %sA, <32 x i8> poison, <16 x i32> <$_LOWHALF_MASK>
  %sA1 = shufflevector <32 x i8> %sA, <32 x i8> poison, <16 x i32> <$_HIGHHALF_MASK>
  %a00 = shufflevector <16 x i8> %sA0, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %a01 = shufflevector <16 x i8> %sA0, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %a10 = shufflevector <16 x i8> %sA1, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %a11 = shufflevector <16 x i8> %sA1, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %wA0l = zext <8 x i8> %a00 to <8 x i32>
  %wA0h = zext <8 x i8> %a01 to <8 x i32>
  %wA1l = zext <8 x i8> %a10 to <8 x i32>
  %wA1h = zext <8 x i8> %a11 to <8 x i32>
  %A0ln = add <8 x i32> %A0l, %wA0l
  %A0hn = add <8 x i32> %A0h, %wA0h
  %A1ln = add <8 x i32> %A1l, %wA1l
  %A1hn = add <8 x i32> %A1h, %wA1h
  %hbr = load <16 x i8>, ptr %tb, align 1
  %hbt = shufflevector <16 x i8> %hbr, <16 x i8> poison, <32 x i32> <$_BROADCAST_MASK>
  %lbr = load <16 x i8>, ptr %tb2, align 1
  %lbt = shufflevector <16 x i8> %lbr, <16 x i8> poison, <32 x i32> <$_BROADCAST_MASK>
  %hhB = call <32 x i8> @llvm.x86.avx2.pshuf.b(<32 x i8> %hbt, <32 x i8> %hi.idx)
  %llB = call <32 x i8> @llvm.x86.avx2.pshuf.b(<32 x i8> %lbt, <32 x i8> %lo.idx)
  %sB = add <32 x i8> %hhB, %llB
  %sB0 = shufflevector <32 x i8> %sB, <32 x i8> poison, <16 x i32> <$_LOWHALF_MASK>
  %sB1 = shufflevector <32 x i8> %sB, <32 x i8> poison, <16 x i32> <$_HIGHHALF_MASK>
  %b00 = shufflevector <16 x i8> %sB0, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %b01 = shufflevector <16 x i8> %sB0, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %b10 = shufflevector <16 x i8> %sB1, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %b11 = shufflevector <16 x i8> %sB1, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %wB0l = zext <8 x i8> %b00 to <8 x i32>
  %wB0h = zext <8 x i8> %b01 to <8 x i32>
  %wB1l = zext <8 x i8> %b10 to <8 x i32>
  %wB1h = zext <8 x i8> %b11 to <8 x i32>
  %B0ln = add <8 x i32> %B0l, %wB0l
  %B0hn = add <8 x i32> %B0h, %wB0h
  %B1ln = add <8 x i32> %B1l, %wB1l
  %B1hn = add <8 x i32> %B1h, %wB1h
  %g.next = add i64 %g, 1
  %done = icmp eq i64 %g.next, %ng
  br i1 %done, label %fin, label %loop

fin:
  %fA0l = uitofp <8 x i32> %A0ln to <8 x float>
  %fA0h = uitofp <8 x i32> %A0hn to <8 x float>
  %fA1l = uitofp <8 x i32> %A1ln to <8 x float>
  %fA1h = uitofp <8 x i32> %A1hn to <8 x float>
  %fB0l = uitofp <8 x i32> %B0ln to <8 x float>
  %fB0h = uitofp <8 x i32> %B0hn to <8 x float>
  %fB1l = uitofp <8 x i32> %B1ln to <8 x float>
  %fB1h = uitofp <8 x i32> %B1hn to <8 x float>
  %sav = insertelement <8 x float> poison, float %sa, i32 0
  %savv = shufflevector <8 x float> %sav, <8 x float> poison, <8 x i32> zeroinitializer
  %bav = insertelement <8 x float> poison, float %ba, i32 0
  %bavv = shufflevector <8 x float> %bav, <8 x float> poison, <8 x i32> zeroinitializer
  %sbv = insertelement <8 x float> poison, float %sb, i32 0
  %sbvv = shufflevector <8 x float> %sbv, <8 x float> poison, <8 x i32> zeroinitializer
  %bbv = insertelement <8 x float> poison, float %bb, i32 0
  %bbvv = shufflevector <8 x float> %bbv, <8 x float> poison, <8 x i32> zeroinitializer
  %mA0l = fmul <8 x float> %fA0l, %savv
  %mA0h = fmul <8 x float> %fA0h, %savv
  %mA1l = fmul <8 x float> %fA1l, %savv
  %mA1h = fmul <8 x float> %fA1h, %savv
  %mB0l = fmul <8 x float> %fB0l, %sbvv
  %mB0h = fmul <8 x float> %fB0h, %sbvv
  %mB1l = fmul <8 x float> %fB1l, %sbvv
  %mB1h = fmul <8 x float> %fB1h, %sbvv
  %rA0l = fadd <8 x float> %mA0l, %bavv
  %rA0h = fadd <8 x float> %mA0h, %bavv
  %rA1l = fadd <8 x float> %mA1l, %bavv
  %rA1h = fadd <8 x float> %mA1h, %bavv
  %rB0l = fadd <8 x float> %mB0l, %bbvv
  %rB0h = fadd <8 x float> %mB0h, %bbvv
  %rB1l = fadd <8 x float> %mB1l, %bbvv
  %rB1h = fadd <8 x float> %mB1h, %bbvv
  store <8 x float> %rA0l, ptr %oa, align 4
  %oa1 = getelementptr float, ptr %oa, i64 8
  store <8 x float> %rA0h, ptr %oa1, align 4
  %oa2 = getelementptr float, ptr %oa, i64 16
  store <8 x float> %rA1l, ptr %oa2, align 4
  %oa3 = getelementptr float, ptr %oa, i64 24
  store <8 x float> %rA1h, ptr %oa3, align 4
  store <8 x float> %rB0l, ptr %ob, align 4
  %ob1 = getelementptr float, ptr %ob, i64 8
  store <8 x float> %rB0h, ptr %ob1, align 4
  %ob2 = getelementptr float, ptr %ob, i64 16
  store <8 x float> %rB1l, ptr %ob2, align 4
  %ob3 = getelementptr float, ptr %ob, i64 24
  store <8 x float> %rB1h, ptr %ob3, align 4
  ret void
}

attributes #0 = { "target-cpu"="x86-64" "target-features"="+avx2" }
"""

function scan_pair2_avx2!(codes::Ptr{UInt8}, la::Ptr{UInt8}, lb::Ptr{UInt8},
                          ng::Int, sa::Float32, ba::Float32, sb::Float32,
                          bb::Float32, oa::Ptr{Float32}, ob::Ptr{Float32})
    Base.llvmcall((SCAN_PAIR2_IR_AVX2, "scan_pair2"), Cvoid,
                  Tuple{Ptr{UInt8},Ptr{UInt8},Ptr{UInt8},Int,Float32,
                        Float32,Float32,Float32,Ptr{Float32},Ptr{Float32}},
                  codes, la, lb, ng, sa, ba, sb, bb, oa, ob)
    nothing
end

# CPU feature probe. `Base.BinaryPlatforms.CPUID` is the only portable
# feature source in Base (there is no public API), so it is wrapped
# defensively: any missing binding, unexpected constant type or probe
# failure falls back to `false`, i.e. the scalar path, rather than
# breaking package load on an unknown toolchain.
function _cpu_feature(name::Symbol)
    Sys.ARCH === :x86_64 || return false
    try
        cp = Base.BinaryPlatforms.CPUID
        isdefined(cp, name) || return false
        cp.test_cpu_feature(getfield(cp, name))
    catch
        false
    end
end

const HAS_AVX2 = _cpu_feature(:JL_X86_avx2)
const HAS_AVX512BW = _cpu_feature(:JL_X86_avx512f) &&
                     _cpu_feature(:JL_X86_avx512bw)

# NEON (Advanced SIMD) is mandatory on aarch64, so no probe is needed;
# every other architecture takes the scalar path.
const HAS_NEON = Sys.ARCH === :aarch64

# Whether the host runs a table-shuffle kernel (`vpshufb`/NEON `tbl1`),
# which reads the 32-entry nibble tables and never the scalar 256-entry
# combined table. Drives both the scan dispatch and the comb-LUT skip.
@inline uses_nibble_kernels() = HAS_AVX512BW || HAS_AVX2 || HAS_NEON

const _CAT64_MASK = join(["i32 $i" for i in 0:63], ", ")
const _BR16X4_MASK = join(["i32 $i" for i in vcat(0:15, 0:15, 0:15, 0:15)], ", ")
const _LO32_MASK = join(["i32 $i" for i in 0:31], ", ")
const _HI32_MASK = join(["i32 $i" for i in 32:63], ", ")

# 64-lane pair kernel: two 32-vector blocks scored per group against one
# pair of table broadcasts. Bit-identical integer sums to the single-block
# kernel; u16 lanes are flushed into u32 every 256 groups (2 * 127 * 256
# < 2^16).
const SCAN_PAIR_IR_AVX512 = """
declare <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8>, <64 x i8>)
define void @scan_pair(ptr %c0, ptr %c1, ptr %lut, i64 %ng,
                       float %scale, float %bias, ptr %out) #0 {
entry:
  br label %loop
loop:
  %g = phi i64 [ 0, %entry ], [ %g.next, %cont ]
  %a0 = phi <32 x i16> [ zeroinitializer, %entry ], [ %a0c, %cont ]
  %a1 = phi <32 x i16> [ zeroinitializer, %entry ], [ %a1c, %cont ]
  %A0 = phi <32 x i32> [ zeroinitializer, %entry ], [ %A0c, %cont ]
  %A1 = phi <32 x i32> [ zeroinitializer, %entry ], [ %A1c, %cont ]
  %off = mul i64 %g, 32
  %p0 = getelementptr i8, ptr %c0, i64 %off
  %p1 = getelementptr i8, ptr %c1, i64 %off
  %tp = getelementptr i8, ptr %lut, i64 %off
  %tp2 = getelementptr i8, ptr %tp, i64 16
  %v0 = load <32 x i8>, ptr %p0, align 1
  %v1 = load <32 x i8>, ptr %p1, align 1
  %v = shufflevector <32 x i8> %v0, <32 x i8> %v1, <64 x i32> <$_CAT64_MASK>
  %hi.idx = lshr <64 x i8> %v, splat (i8 4)
  %lo.idx = and <64 x i8> %v, splat (i8 15)
  %hr = load <16 x i8>, ptr %tp, align 1
  %ht = shufflevector <16 x i8> %hr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %lr = load <16 x i8>, ptr %tp2, align 1
  %lt = shufflevector <16 x i8> %lr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %hil = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %ht, <64 x i8> %hi.idx)
  %lol = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %lt, <64 x i8> %lo.idx)
  %sum = add <64 x i8> %hil, %lol
  %s0 = shufflevector <64 x i8> %sum, <64 x i8> poison, <32 x i32> <$_LO32_MASK>
  %s1 = shufflevector <64 x i8> %sum, <64 x i8> poison, <32 x i32> <$_HI32_MASK>
  %w0 = zext <32 x i8> %s0 to <32 x i16>
  %w1 = zext <32 x i8> %s1 to <32 x i16>
  %a0n = add <32 x i16> %a0, %w0
  %a1n = add <32 x i16> %a1, %w1
  %g.next = add i64 %g, 1
  %dof = and i64 %g.next, 255
  %doflush = icmp eq i64 %dof, 0
  br i1 %doflush, label %flush, label %cont

flush:
  %ea0 = zext <32 x i16> %a0n to <32 x i32>
  %ea1 = zext <32 x i16> %a1n to <32 x i32>
  %A0b = add <32 x i32> %A0, %ea0
  %A1b = add <32 x i32> %A1, %ea1
  br label %cont

cont:
  %A0c = phi <32 x i32> [ %A0b, %flush ], [ %A0, %loop ]
  %A1c = phi <32 x i32> [ %A1b, %flush ], [ %A1, %loop ]
  %a0c = phi <32 x i16> [ zeroinitializer, %flush ], [ %a0n, %loop ]
  %a1c = phi <32 x i16> [ zeroinitializer, %flush ], [ %a1n, %loop ]
  %done = icmp eq i64 %g.next, %ng
  br i1 %done, label %fin, label %loop

fin:
  %ea0f = zext <32 x i16> %a0c to <32 x i32>
  %ea1f = zext <32 x i16> %a1c to <32 x i32>
  %F0 = add <32 x i32> %A0c, %ea0f
  %F1 = add <32 x i32> %A1c, %ea1f
  %f0 = uitofp <32 x i32> %F0 to <32 x float>
  %f1 = uitofp <32 x i32> %F1 to <32 x float>
  %scv = insertelement <32 x float> poison, float %scale, i32 0
  %scv2 = shufflevector <32 x float> %scv, <32 x float> poison, <32 x i32> zeroinitializer
  %biv = insertelement <32 x float> poison, float %bias, i32 0
  %biv2 = shufflevector <32 x float> %biv, <32 x float> poison, <32 x i32> zeroinitializer
  %m0 = fmul <32 x float> %f0, %scv2
  %m1 = fmul <32 x float> %f1, %scv2
  %b0 = fadd <32 x float> %m0, %biv2
  %b1 = fadd <32 x float> %m1, %biv2
  store <32 x float> %b0, ptr %out, align 4
  %out1 = getelementptr float, ptr %out, i64 32
  store <32 x float> %b1, ptr %out1, align 4
  ret void
}

attributes #0 = { "target-features"="+avx512f,+avx512bw" }
"""

function scan_pair_avx512!(c0::Ptr{UInt8}, c1::Ptr{UInt8}, lut::Ptr{UInt8}, ng::Int,
                           scale::Float32, bias::Float32, out::Ptr{Float32})
    Base.llvmcall((SCAN_PAIR_IR_AVX512, "scan_pair"), Cvoid,
                  Tuple{Ptr{UInt8},Ptr{UInt8},Ptr{UInt8},Int,Float32,Float32,
                        Ptr{Float32}},
                  c0, c1, lut, ng, scale, bias, out)
    nothing
end

# Two queries per code pass: the same 64 code bytes are shuffled against
# both queries' tables, so a pair of queries costs ~1.4 single-query
# passes instead of ~2.0 and reads the codes once. Scores remain
# bit-identical to the single-query kernel.
const SCAN_PAIR2_IR_AVX512 = """
declare <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8>, <64 x i8>)
define void @scan_pair2(ptr %c0, ptr %c1, ptr %la, ptr %lb, i64 %ng,
                        float %sa, float %ba, float %sb, float %bb,
                        ptr %oa, ptr %ob) #0 {
entry:
  br label %loop
loop:
  %g = phi i64 [ 0, %entry ], [ %gn, %cont ]
  %a0 = phi <32 x i16> [ zeroinitializer, %entry ], [ %a0c, %cont ]
  %a1 = phi <32 x i16> [ zeroinitializer, %entry ], [ %a1c, %cont ]
  %b0 = phi <32 x i16> [ zeroinitializer, %entry ], [ %b0c, %cont ]
  %b1 = phi <32 x i16> [ zeroinitializer, %entry ], [ %b1c, %cont ]
  %A0 = phi <32 x i32> [ zeroinitializer, %entry ], [ %A0c, %cont ]
  %A1 = phi <32 x i32> [ zeroinitializer, %entry ], [ %A1c, %cont ]
  %B0 = phi <32 x i32> [ zeroinitializer, %entry ], [ %B0c, %cont ]
  %B1 = phi <32 x i32> [ zeroinitializer, %entry ], [ %B1c, %cont ]
  %off = mul i64 %g, 32
  %p0 = getelementptr i8, ptr %c0, i64 %off
  %p1 = getelementptr i8, ptr %c1, i64 %off
  %ta = getelementptr i8, ptr %la, i64 %off
  %ta2 = getelementptr i8, ptr %ta, i64 16
  %tb = getelementptr i8, ptr %lb, i64 %off
  %tb2 = getelementptr i8, ptr %tb, i64 16
  %v0 = load <32 x i8>, ptr %p0, align 1
  %v1 = load <32 x i8>, ptr %p1, align 1
  %v = shufflevector <32 x i8> %v0, <32 x i8> %v1, <64 x i32> <$_CAT64_MASK>
  %hidx = lshr <64 x i8> %v, splat (i8 4)
  %loidx = and <64 x i8> %v, splat (i8 15)
  %har = load <16 x i8>, ptr %ta, align 1
  %hat = shufflevector <16 x i8> %har, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %lar = load <16 x i8>, ptr %ta2, align 1
  %lat = shufflevector <16 x i8> %lar, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %hbr = load <16 x i8>, ptr %tb, align 1
  %hbt = shufflevector <16 x i8> %hbr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %lbr = load <16 x i8>, ptr %tb2, align 1
  %lbt = shufflevector <16 x i8> %lbr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %hhA = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %hat, <64 x i8> %hidx)
  %llA = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %lat, <64 x i8> %loidx)
  %hhB = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %hbt, <64 x i8> %hidx)
  %llB = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %lbt, <64 x i8> %loidx)
  %sA = add <64 x i8> %hhA, %llA
  %sB = add <64 x i8> %hhB, %llB
  %sA0 = shufflevector <64 x i8> %sA, <64 x i8> poison, <32 x i32> <$_LO32_MASK>
  %sA1 = shufflevector <64 x i8> %sA, <64 x i8> poison, <32 x i32> <$_HI32_MASK>
  %sB0 = shufflevector <64 x i8> %sB, <64 x i8> poison, <32 x i32> <$_LO32_MASK>
  %sB1 = shufflevector <64 x i8> %sB, <64 x i8> poison, <32 x i32> <$_HI32_MASK>
  %wA0 = zext <32 x i8> %sA0 to <32 x i16>
  %wA1 = zext <32 x i8> %sA1 to <32 x i16>
  %wB0 = zext <32 x i8> %sB0 to <32 x i16>
  %wB1 = zext <32 x i8> %sB1 to <32 x i16>
  %a0n = add <32 x i16> %a0, %wA0
  %a1n = add <32 x i16> %a1, %wA1
  %b0n = add <32 x i16> %b0, %wB0
  %b1n = add <32 x i16> %b1, %wB1
  %gn = add i64 %g, 1
  %dof = and i64 %gn, 255
  %doflush = icmp eq i64 %dof, 0
  br i1 %doflush, label %flush, label %cont

flush:
  %eA0 = zext <32 x i16> %a0n to <32 x i32>
  %eA1 = zext <32 x i16> %a1n to <32 x i32>
  %eB0 = zext <32 x i16> %b0n to <32 x i32>
  %eB1 = zext <32 x i16> %b1n to <32 x i32>
  %A0b = add <32 x i32> %A0, %eA0
  %A1b = add <32 x i32> %A1, %eA1
  %B0b = add <32 x i32> %B0, %eB0
  %B1b = add <32 x i32> %B1, %eB1
  br label %cont

cont:
  %A0c = phi <32 x i32> [ %A0b, %flush ], [ %A0, %loop ]
  %A1c = phi <32 x i32> [ %A1b, %flush ], [ %A1, %loop ]
  %B0c = phi <32 x i32> [ %B0b, %flush ], [ %B0, %loop ]
  %B1c = phi <32 x i32> [ %B1b, %flush ], [ %B1, %loop ]
  %a0c = phi <32 x i16> [ zeroinitializer, %flush ], [ %a0n, %loop ]
  %a1c = phi <32 x i16> [ zeroinitializer, %flush ], [ %a1n, %loop ]
  %b0c = phi <32 x i16> [ zeroinitializer, %flush ], [ %b0n, %loop ]
  %b1c = phi <32 x i16> [ zeroinitializer, %flush ], [ %b1n, %loop ]
  %done = icmp eq i64 %gn, %ng
  br i1 %done, label %fin, label %loop

fin:
  %ea0 = zext <32 x i16> %a0c to <32 x i32>
  %ea1 = zext <32 x i16> %a1c to <32 x i32>
  %eb0 = zext <32 x i16> %b0c to <32 x i32>
  %eb1 = zext <32 x i16> %b1c to <32 x i32>
  %fA0i = add <32 x i32> %A0c, %ea0
  %fA1i = add <32 x i32> %A1c, %ea1
  %fB0i = add <32 x i32> %B0c, %eb0
  %fB1i = add <32 x i32> %B1c, %eb1
  %fA0 = uitofp <32 x i32> %fA0i to <32 x float>
  %fA1 = uitofp <32 x i32> %fA1i to <32 x float>
  %fB0 = uitofp <32 x i32> %fB0i to <32 x float>
  %fB1 = uitofp <32 x i32> %fB1i to <32 x float>
  %sav = insertelement <32 x float> poison, float %sa, i32 0
  %savv = shufflevector <32 x float> %sav, <32 x float> poison, <32 x i32> zeroinitializer
  %bav = insertelement <32 x float> poison, float %ba, i32 0
  %bavv = shufflevector <32 x float> %bav, <32 x float> poison, <32 x i32> zeroinitializer
  %sbv = insertelement <32 x float> poison, float %sb, i32 0
  %sbvv = shufflevector <32 x float> %sbv, <32 x float> poison, <32 x i32> zeroinitializer
  %bbv = insertelement <32 x float> poison, float %bb, i32 0
  %bbvv = shufflevector <32 x float> %bbv, <32 x float> poison, <32 x i32> zeroinitializer
  %mA0 = fmul <32 x float> %fA0, %savv
  %mA1 = fmul <32 x float> %fA1, %savv
  %mB0 = fmul <32 x float> %fB0, %sbvv
  %mB1 = fmul <32 x float> %fB1, %sbvv
  %rA0 = fadd <32 x float> %mA0, %bavv
  %rA1 = fadd <32 x float> %mA1, %bavv
  %rB0 = fadd <32 x float> %mB0, %bbvv
  %rB1 = fadd <32 x float> %mB1, %bbvv
  store <32 x float> %rA0, ptr %oa, align 4
  %oa1 = getelementptr float, ptr %oa, i64 32
  store <32 x float> %rA1, ptr %oa1, align 4
  store <32 x float> %rB0, ptr %ob, align 4
  %ob1 = getelementptr float, ptr %ob, i64 32
  store <32 x float> %rB1, ptr %ob1, align 4
  ret void
}

attributes #0 = { "target-features"="+avx512f,+avx512bw" }
"""

function scan_pair2_avx512!(c0::Ptr{UInt8}, c1::Ptr{UInt8}, la::Ptr{UInt8},
                            lb::Ptr{UInt8}, ng::Int, sa::Float32, ba::Float32,
                            sb::Float32, bb::Float32, oa::Ptr{Float32},
                            ob::Ptr{Float32})
    Base.llvmcall((SCAN_PAIR2_IR_AVX512, "scan_pair2"), Cvoid,
                  Tuple{Ptr{UInt8},Ptr{UInt8},Ptr{UInt8},Ptr{UInt8},Int,
                        Float32,Float32,Float32,Float32,Ptr{Float32},
                        Ptr{Float32}},
                  c0, c1, la, lb, ng, sa, ba, sb, bb, oa, ob)
    nothing
end

# Four queries per code pass on AVX-512BW: two blocks' codes are loaded
# and nibble-expanded once per group and shuffled against four queries'
# tables, halving the code stream per query relative to the two-query
# pair kernel. Per-lane sums accumulate in u16 and flush every 256
# groups into f32 totals kept in the output buffers (every total is an
# integer below 2^24, so the f32 sums are exact); the epilogue applies
# the classic `scale * Float32(total) + bias` per lane, keeping scores
# bit-identical to the scalar kernel.
const SCAN_QUAD_IR_AVX512 = """
declare <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8>, <64 x i8>)
define void @scan_quad(ptr %codes, ptr %la, ptr %lb, ptr %lc, ptr %ld,
                       i64 %ng, float %sa, float %ba, float %sb, float %bb,
                       float %sc, float %bc, float %sd, float %bd,
                       ptr %oa, ptr %ob, ptr %oc, ptr %od) #0 {
entry:
  store <32 x float> zeroinitializer, ptr %oa, align 4
  %oA1 = getelementptr float, ptr %oa, i64 32
  store <32 x float> zeroinitializer, ptr %oA1, align 4
  store <32 x float> zeroinitializer, ptr %ob, align 4
  %oB1 = getelementptr float, ptr %ob, i64 32
  store <32 x float> zeroinitializer, ptr %oB1, align 4
  store <32 x float> zeroinitializer, ptr %oc, align 4
  %oC1 = getelementptr float, ptr %oc, i64 32
  store <32 x float> zeroinitializer, ptr %oC1, align 4
  store <32 x float> zeroinitializer, ptr %od, align 4
  %oD1 = getelementptr float, ptr %od, i64 32
  store <32 x float> zeroinitializer, ptr %oD1, align 4
  %stride = mul i64 %ng, 32
  br label %loop

loop:
  %g = phi i64 [ 0, %entry ], [ %gn, %cont ]
  %aA0 = phi <32 x i16> [ zeroinitializer, %entry ], [ %aA0c, %cont ]
  %aA1 = phi <32 x i16> [ zeroinitializer, %entry ], [ %aA1c, %cont ]
  %aB0 = phi <32 x i16> [ zeroinitializer, %entry ], [ %aB0c, %cont ]
  %aB1 = phi <32 x i16> [ zeroinitializer, %entry ], [ %aB1c, %cont ]
  %aC0 = phi <32 x i16> [ zeroinitializer, %entry ], [ %aC0c, %cont ]
  %aC1 = phi <32 x i16> [ zeroinitializer, %entry ], [ %aC1c, %cont ]
  %aD0 = phi <32 x i16> [ zeroinitializer, %entry ], [ %aD0c, %cont ]
  %aD1 = phi <32 x i16> [ zeroinitializer, %entry ], [ %aD1c, %cont ]
  %off = mul i64 %g, 32
  %p0 = getelementptr i8, ptr %codes, i64 %off
  %p1 = getelementptr i8, ptr %p0, i64 %stride
  %v0 = load <32 x i8>, ptr %p0, align 1
  %v1 = load <32 x i8>, ptr %p1, align 1
  %v = shufflevector <32 x i8> %v0, <32 x i8> %v1, <64 x i32> <$_CAT64_MASK>
  %hi.idx = lshr <64 x i8> %v, splat (i8 4)
  %lo.idx = and <64 x i8> %v, splat (i8 15)
  %tA = getelementptr i8, ptr %la, i64 %off
  %tA2 = getelementptr i8, ptr %tA, i64 16
  %hAr = load <16 x i8>, ptr %tA, align 1
  %hAt = shufflevector <16 x i8> %hAr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %lAr = load <16 x i8>, ptr %tA2, align 1
  %lAt = shufflevector <16 x i8> %lAr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %hhA = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %hAt, <64 x i8> %hi.idx)
  %llA = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %lAt, <64 x i8> %lo.idx)
  %sA = add <64 x i8> %hhA, %llA
  %sA0 = shufflevector <64 x i8> %sA, <64 x i8> poison, <32 x i32> <$_LO32_MASK>
  %sA1 = shufflevector <64 x i8> %sA, <64 x i8> poison, <32 x i32> <$_HI32_MASK>
  %wA0 = zext <32 x i8> %sA0 to <32 x i16>
  %wA1 = zext <32 x i8> %sA1 to <32 x i16>
  %aA0n = add <32 x i16> %aA0, %wA0
  %aA1n = add <32 x i16> %aA1, %wA1
  %tB = getelementptr i8, ptr %lb, i64 %off
  %tB2 = getelementptr i8, ptr %tB, i64 16
  %hBr = load <16 x i8>, ptr %tB, align 1
  %hBt = shufflevector <16 x i8> %hBr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %lBr = load <16 x i8>, ptr %tB2, align 1
  %lBt = shufflevector <16 x i8> %lBr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %hhB = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %hBt, <64 x i8> %hi.idx)
  %llB = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %lBt, <64 x i8> %lo.idx)
  %sB = add <64 x i8> %hhB, %llB
  %sB0 = shufflevector <64 x i8> %sB, <64 x i8> poison, <32 x i32> <$_LO32_MASK>
  %sB1 = shufflevector <64 x i8> %sB, <64 x i8> poison, <32 x i32> <$_HI32_MASK>
  %wB0 = zext <32 x i8> %sB0 to <32 x i16>
  %wB1 = zext <32 x i8> %sB1 to <32 x i16>
  %aB0n = add <32 x i16> %aB0, %wB0
  %aB1n = add <32 x i16> %aB1, %wB1
  %tC = getelementptr i8, ptr %lc, i64 %off
  %tC2 = getelementptr i8, ptr %tC, i64 16
  %hCr = load <16 x i8>, ptr %tC, align 1
  %hCt = shufflevector <16 x i8> %hCr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %lCr = load <16 x i8>, ptr %tC2, align 1
  %lCt = shufflevector <16 x i8> %lCr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %hhC = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %hCt, <64 x i8> %hi.idx)
  %llC = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %lCt, <64 x i8> %lo.idx)
  %sC = add <64 x i8> %hhC, %llC
  %sC0 = shufflevector <64 x i8> %sC, <64 x i8> poison, <32 x i32> <$_LO32_MASK>
  %sC1 = shufflevector <64 x i8> %sC, <64 x i8> poison, <32 x i32> <$_HI32_MASK>
  %wC0 = zext <32 x i8> %sC0 to <32 x i16>
  %wC1 = zext <32 x i8> %sC1 to <32 x i16>
  %aC0n = add <32 x i16> %aC0, %wC0
  %aC1n = add <32 x i16> %aC1, %wC1
  %tD = getelementptr i8, ptr %ld, i64 %off
  %tD2 = getelementptr i8, ptr %tD, i64 16
  %hDr = load <16 x i8>, ptr %tD, align 1
  %hDt = shufflevector <16 x i8> %hDr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %lDr = load <16 x i8>, ptr %tD2, align 1
  %lDt = shufflevector <16 x i8> %lDr, <16 x i8> poison, <64 x i32> <$_BR16X4_MASK>
  %hhD = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %hDt, <64 x i8> %hi.idx)
  %llD = call <64 x i8> @llvm.x86.avx512.pshuf.b.512(<64 x i8> %lDt, <64 x i8> %lo.idx)
  %sD = add <64 x i8> %hhD, %llD
  %sD0 = shufflevector <64 x i8> %sD, <64 x i8> poison, <32 x i32> <$_LO32_MASK>
  %sD1 = shufflevector <64 x i8> %sD, <64 x i8> poison, <32 x i32> <$_HI32_MASK>
  %wD0 = zext <32 x i8> %sD0 to <32 x i16>
  %wD1 = zext <32 x i8> %sD1 to <32 x i16>
  %aD0n = add <32 x i16> %aD0, %wD0
  %aD1n = add <32 x i16> %aD1, %wD1
  %gn = add i64 %g, 1
  %dof = and i64 %gn, 255
  %doflush = icmp eq i64 %dof, 0
  br i1 %doflush, label %flush, label %cont

flush:
  %fA0i = zext <32 x i16> %aA0n to <32 x i32>
  %fA0f = uitofp <32 x i32> %fA0i to <32 x float>
  %oldA0 = load <32 x float>, ptr %oa, align 4
  %sumA0 = fadd <32 x float> %oldA0, %fA0f
  store <32 x float> %sumA0, ptr %oa, align 4
  %fA1i = zext <32 x i16> %aA1n to <32 x i32>
  %fA1f = uitofp <32 x i32> %fA1i to <32 x float>
  %oldA1 = load <32 x float>, ptr %oA1, align 4
  %sumA1 = fadd <32 x float> %oldA1, %fA1f
  store <32 x float> %sumA1, ptr %oA1, align 4
  %fB0i = zext <32 x i16> %aB0n to <32 x i32>
  %fB0f = uitofp <32 x i32> %fB0i to <32 x float>
  %oldB0 = load <32 x float>, ptr %ob, align 4
  %sumB0 = fadd <32 x float> %oldB0, %fB0f
  store <32 x float> %sumB0, ptr %ob, align 4
  %fB1i = zext <32 x i16> %aB1n to <32 x i32>
  %fB1f = uitofp <32 x i32> %fB1i to <32 x float>
  %oldB1 = load <32 x float>, ptr %oB1, align 4
  %sumB1 = fadd <32 x float> %oldB1, %fB1f
  store <32 x float> %sumB1, ptr %oB1, align 4
  %fC0i = zext <32 x i16> %aC0n to <32 x i32>
  %fC0f = uitofp <32 x i32> %fC0i to <32 x float>
  %oldC0 = load <32 x float>, ptr %oc, align 4
  %sumC0 = fadd <32 x float> %oldC0, %fC0f
  store <32 x float> %sumC0, ptr %oc, align 4
  %fC1i = zext <32 x i16> %aC1n to <32 x i32>
  %fC1f = uitofp <32 x i32> %fC1i to <32 x float>
  %oldC1 = load <32 x float>, ptr %oC1, align 4
  %sumC1 = fadd <32 x float> %oldC1, %fC1f
  store <32 x float> %sumC1, ptr %oC1, align 4
  %fD0i = zext <32 x i16> %aD0n to <32 x i32>
  %fD0f = uitofp <32 x i32> %fD0i to <32 x float>
  %oldD0 = load <32 x float>, ptr %od, align 4
  %sumD0 = fadd <32 x float> %oldD0, %fD0f
  store <32 x float> %sumD0, ptr %od, align 4
  %fD1i = zext <32 x i16> %aD1n to <32 x i32>
  %fD1f = uitofp <32 x i32> %fD1i to <32 x float>
  %oldD1 = load <32 x float>, ptr %oD1, align 4
  %sumD1 = fadd <32 x float> %oldD1, %fD1f
  store <32 x float> %sumD1, ptr %oD1, align 4
  br label %cont

cont:
  %aA0c = phi <32 x i16> [ zeroinitializer, %flush ], [ %aA0n, %loop ]
  %aA1c = phi <32 x i16> [ zeroinitializer, %flush ], [ %aA1n, %loop ]
  %aB0c = phi <32 x i16> [ zeroinitializer, %flush ], [ %aB0n, %loop ]
  %aB1c = phi <32 x i16> [ zeroinitializer, %flush ], [ %aB1n, %loop ]
  %aC0c = phi <32 x i16> [ zeroinitializer, %flush ], [ %aC0n, %loop ]
  %aC1c = phi <32 x i16> [ zeroinitializer, %flush ], [ %aC1n, %loop ]
  %aD0c = phi <32 x i16> [ zeroinitializer, %flush ], [ %aD0n, %loop ]
  %aD1c = phi <32 x i16> [ zeroinitializer, %flush ], [ %aD1n, %loop ]
  %done = icmp eq i64 %gn, %ng
  br i1 %done, label %fin, label %loop

fin:
  %savA = insertelement <32 x float> poison, float %sa, i32 0
  %savAv = shufflevector <32 x float> %savA, <32 x float> poison, <32 x i32> zeroinitializer
  %bavA = insertelement <32 x float> poison, float %ba, i32 0
  %bavAv = shufflevector <32 x float> %bavA, <32 x float> poison, <32 x i32> zeroinitializer
  %rA0i = zext <32 x i16> %aA0c to <32 x i32>
  %rA0f = uitofp <32 x i32> %rA0i to <32 x float>
  %rA0o = load <32 x float>, ptr %oa, align 4
  %rA0s = fadd <32 x float> %rA0o, %rA0f
  %mA0 = fmul <32 x float> %rA0s, %savAv
  %bA0 = fadd <32 x float> %mA0, %bavAv
  store <32 x float> %bA0, ptr %oa, align 4
  %rA1i = zext <32 x i16> %aA1c to <32 x i32>
  %rA1f = uitofp <32 x i32> %rA1i to <32 x float>
  %rA1o = load <32 x float>, ptr %oA1, align 4
  %rA1s = fadd <32 x float> %rA1o, %rA1f
  %mA1 = fmul <32 x float> %rA1s, %savAv
  %bA1 = fadd <32 x float> %mA1, %bavAv
  store <32 x float> %bA1, ptr %oA1, align 4
  %savB = insertelement <32 x float> poison, float %sb, i32 0
  %savBv = shufflevector <32 x float> %savB, <32 x float> poison, <32 x i32> zeroinitializer
  %bavB = insertelement <32 x float> poison, float %bb, i32 0
  %bavBv = shufflevector <32 x float> %bavB, <32 x float> poison, <32 x i32> zeroinitializer
  %rB0i = zext <32 x i16> %aB0c to <32 x i32>
  %rB0f = uitofp <32 x i32> %rB0i to <32 x float>
  %rB0o = load <32 x float>, ptr %ob, align 4
  %rB0s = fadd <32 x float> %rB0o, %rB0f
  %mB0 = fmul <32 x float> %rB0s, %savBv
  %bB0 = fadd <32 x float> %mB0, %bavBv
  store <32 x float> %bB0, ptr %ob, align 4
  %rB1i = zext <32 x i16> %aB1c to <32 x i32>
  %rB1f = uitofp <32 x i32> %rB1i to <32 x float>
  %rB1o = load <32 x float>, ptr %oB1, align 4
  %rB1s = fadd <32 x float> %rB1o, %rB1f
  %mB1 = fmul <32 x float> %rB1s, %savBv
  %bB1 = fadd <32 x float> %mB1, %bavBv
  store <32 x float> %bB1, ptr %oB1, align 4
  %savC = insertelement <32 x float> poison, float %sc, i32 0
  %savCv = shufflevector <32 x float> %savC, <32 x float> poison, <32 x i32> zeroinitializer
  %bavC = insertelement <32 x float> poison, float %bc, i32 0
  %bavCv = shufflevector <32 x float> %bavC, <32 x float> poison, <32 x i32> zeroinitializer
  %rC0i = zext <32 x i16> %aC0c to <32 x i32>
  %rC0f = uitofp <32 x i32> %rC0i to <32 x float>
  %rC0o = load <32 x float>, ptr %oc, align 4
  %rC0s = fadd <32 x float> %rC0o, %rC0f
  %mC0 = fmul <32 x float> %rC0s, %savCv
  %bC0 = fadd <32 x float> %mC0, %bavCv
  store <32 x float> %bC0, ptr %oc, align 4
  %rC1i = zext <32 x i16> %aC1c to <32 x i32>
  %rC1f = uitofp <32 x i32> %rC1i to <32 x float>
  %rC1o = load <32 x float>, ptr %oC1, align 4
  %rC1s = fadd <32 x float> %rC1o, %rC1f
  %mC1 = fmul <32 x float> %rC1s, %savCv
  %bC1 = fadd <32 x float> %mC1, %bavCv
  store <32 x float> %bC1, ptr %oC1, align 4
  %savD = insertelement <32 x float> poison, float %sd, i32 0
  %savDv = shufflevector <32 x float> %savD, <32 x float> poison, <32 x i32> zeroinitializer
  %bavD = insertelement <32 x float> poison, float %bd, i32 0
  %bavDv = shufflevector <32 x float> %bavD, <32 x float> poison, <32 x i32> zeroinitializer
  %rD0i = zext <32 x i16> %aD0c to <32 x i32>
  %rD0f = uitofp <32 x i32> %rD0i to <32 x float>
  %rD0o = load <32 x float>, ptr %od, align 4
  %rD0s = fadd <32 x float> %rD0o, %rD0f
  %mD0 = fmul <32 x float> %rD0s, %savDv
  %bD0 = fadd <32 x float> %mD0, %bavDv
  store <32 x float> %bD0, ptr %od, align 4
  %rD1i = zext <32 x i16> %aD1c to <32 x i32>
  %rD1f = uitofp <32 x i32> %rD1i to <32 x float>
  %rD1o = load <32 x float>, ptr %oD1, align 4
  %rD1s = fadd <32 x float> %rD1o, %rD1f
  %mD1 = fmul <32 x float> %rD1s, %savDv
  %bD1 = fadd <32 x float> %mD1, %bavDv
  store <32 x float> %bD1, ptr %oD1, align 4
  ret void
}

attributes #0 = { "target-features"="+avx512f,+avx512bw" }
"""

function scan_quad_avx512!(codes::Ptr{UInt8}, la::Ptr{UInt8}, lb::Ptr{UInt8},
                           lc::Ptr{UInt8}, ld::Ptr{UInt8}, ng::Int,
                           sa::Float32, ba::Float32, sb::Float32, bb::Float32,
                           sc::Float32, bc::Float32, sd::Float32, bd::Float32,
                           oa::Ptr{Float32}, ob::Ptr{Float32},
                           oc::Ptr{Float32}, od::Ptr{Float32})
    Base.llvmcall((SCAN_QUAD_IR_AVX512, "scan_quad"), Cvoid,
                  Tuple{Ptr{UInt8},Ptr{UInt8},Ptr{UInt8},Ptr{UInt8},Ptr{UInt8},
                        Int,Float32,Float32,Float32,Float32,Float32,Float32,
                        Float32,Float32,Ptr{Float32},Ptr{Float32},
                        Ptr{Float32},Ptr{Float32}},
                  codes, la, lb, lc, ld, ng,
                  sa, ba, sb, bb, sc, bc, sd, bd, oa, ob, oc, od)
    nothing
end

# ── aarch64 NEON kernels ───────────────────────────────────────────────────
#
# Same contract as the AVX2 kernels, one 128-bit lane at a time: each
# `tbl1` resolves 16 code bytes against a 16-entry nibble sub-table, the
# two nibble results are byte-added, widened to u16 and flushed into u32
# accumulators every 256 groups (254 * 256 < 2^16), so the final integer
# totals and the single `scale * Float32(total) + bias` stay bit-identical
# to the scalar kernel. NEON is mandatory on aarch64, so `HAS_NEON` needs
# no probe; every other architecture runs the scalar path.

const _TBL1_DECL = "declare <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8>, <16 x i8>)"

const SCAN_IR_NEON = """
$_TBL1_DECL
define void @scan_block(ptr %codes, ptr %lut, i64 %ng,
                        float %scale, float %bias, ptr %out) #0 {
entry:
  br label %loop

loop:
  %g = phi i64 [ 0, %entry ], [ %gn, %cont ]
  %a0 = phi <8 x i16> [ zeroinitializer, %entry ], [ %a0c, %cont ]
  %a1 = phi <8 x i16> [ zeroinitializer, %entry ], [ %a1c, %cont ]
  %a2 = phi <8 x i16> [ zeroinitializer, %entry ], [ %a2c, %cont ]
  %a3 = phi <8 x i16> [ zeroinitializer, %entry ], [ %a3c, %cont ]
  %A0 = phi <8 x i32> [ zeroinitializer, %entry ], [ %A0c, %cont ]
  %A1 = phi <8 x i32> [ zeroinitializer, %entry ], [ %A1c, %cont ]
  %A2 = phi <8 x i32> [ zeroinitializer, %entry ], [ %A2c, %cont ]
  %A3 = phi <8 x i32> [ zeroinitializer, %entry ], [ %A3c, %cont ]
  %off = mul i64 %g, 32
  %cp = getelementptr i8, ptr %codes, i64 %off
  %tp = getelementptr i8, ptr %lut, i64 %off
  %tp2 = getelementptr i8, ptr %tp, i64 16
  %htab = load <16 x i8>, ptr %tp, align 1
  %ltab = load <16 x i8>, ptr %tp2, align 1
  %v0 = load <16 x i8>, ptr %cp, align 1
  %hi0 = lshr <16 x i8> %v0, splat (i8 4)
  %lo0 = and <16 x i8> %v0, splat (i8 15)
  %h0 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %htab, <16 x i8> %hi0)
  %l0 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %ltab, <16 x i8> %lo0)
  %s0 = add <16 x i8> %h0, %l0
  %cp1 = getelementptr i8, ptr %cp, i64 16
  %v1 = load <16 x i8>, ptr %cp1, align 1
  %hi1 = lshr <16 x i8> %v1, splat (i8 4)
  %lo1 = and <16 x i8> %v1, splat (i8 15)
  %h1 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %htab, <16 x i8> %hi1)
  %l1 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %ltab, <16 x i8> %lo1)
  %s1 = add <16 x i8> %h1, %l1
  %s0lo = shufflevector <16 x i8> %s0, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %s0hi = shufflevector <16 x i8> %s0, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %s1lo = shufflevector <16 x i8> %s1, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %s1hi = shufflevector <16 x i8> %s1, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %w0 = zext <8 x i8> %s0lo to <8 x i16>
  %w1 = zext <8 x i8> %s0hi to <8 x i16>
  %w2 = zext <8 x i8> %s1lo to <8 x i16>
  %w3 = zext <8 x i8> %s1hi to <8 x i16>
  %a0n = add <8 x i16> %a0, %w0
  %a1n = add <8 x i16> %a1, %w1
  %a2n = add <8 x i16> %a2, %w2
  %a3n = add <8 x i16> %a3, %w3
  %gn = add i64 %g, 1
  %dof = and i64 %gn, 255
  %doflush = icmp eq i64 %dof, 0
  br i1 %doflush, label %flush, label %cont

flush:
  %e0 = zext <8 x i16> %a0n to <8 x i32>
  %e1 = zext <8 x i16> %a1n to <8 x i32>
  %e2 = zext <8 x i16> %a2n to <8 x i32>
  %e3 = zext <8 x i16> %a3n to <8 x i32>
  %A0b = add <8 x i32> %A0, %e0
  %A1b = add <8 x i32> %A1, %e1
  %A2b = add <8 x i32> %A2, %e2
  %A3b = add <8 x i32> %A3, %e3
  br label %cont

cont:
  %A0c = phi <8 x i32> [ %A0b, %flush ], [ %A0, %loop ]
  %A1c = phi <8 x i32> [ %A1b, %flush ], [ %A1, %loop ]
  %A2c = phi <8 x i32> [ %A2b, %flush ], [ %A2, %loop ]
  %A3c = phi <8 x i32> [ %A3b, %flush ], [ %A3, %loop ]
  %a0c = phi <8 x i16> [ zeroinitializer, %flush ], [ %a0n, %loop ]
  %a1c = phi <8 x i16> [ zeroinitializer, %flush ], [ %a1n, %loop ]
  %a2c = phi <8 x i16> [ zeroinitializer, %flush ], [ %a2n, %loop ]
  %a3c = phi <8 x i16> [ zeroinitializer, %flush ], [ %a3n, %loop ]
  %done = icmp eq i64 %gn, %ng
  br i1 %done, label %fin, label %loop

fin:
  %fe0 = zext <8 x i16> %a0c to <8 x i32>
  %fe1 = zext <8 x i16> %a1c to <8 x i32>
  %fe2 = zext <8 x i16> %a2c to <8 x i32>
  %fe3 = zext <8 x i16> %a3c to <8 x i32>
  %F0i = add <8 x i32> %A0c, %fe0
  %F1i = add <8 x i32> %A1c, %fe1
  %F2i = add <8 x i32> %A2c, %fe2
  %F3i = add <8 x i32> %A3c, %fe3
  %f0 = uitofp <8 x i32> %F0i to <8 x float>
  %f1 = uitofp <8 x i32> %F1i to <8 x float>
  %f2 = uitofp <8 x i32> %F2i to <8 x float>
  %f3 = uitofp <8 x i32> %F3i to <8 x float>
  %scv = insertelement <8 x float> poison, float %scale, i32 0
  %scv2 = shufflevector <8 x float> %scv, <8 x float> poison, <8 x i32> zeroinitializer
  %biv = insertelement <8 x float> poison, float %bias, i32 0
  %biv2 = shufflevector <8 x float> %biv, <8 x float> poison, <8 x i32> zeroinitializer
  %m0 = fmul <8 x float> %f0, %scv2
  %m1 = fmul <8 x float> %f1, %scv2
  %m2 = fmul <8 x float> %f2, %scv2
  %m3 = fmul <8 x float> %f3, %scv2
  %r0 = fadd <8 x float> %m0, %biv2
  %r1 = fadd <8 x float> %m1, %biv2
  %r2 = fadd <8 x float> %m2, %biv2
  %r3 = fadd <8 x float> %m3, %biv2
  store <8 x float> %r0, ptr %out, align 4
  %out1 = getelementptr float, ptr %out, i64 8
  store <8 x float> %r1, ptr %out1, align 4
  %out2 = getelementptr float, ptr %out, i64 16
  store <8 x float> %r2, ptr %out2, align 4
  %out3 = getelementptr float, ptr %out, i64 24
  store <8 x float> %r3, ptr %out3, align 4
  ret void
}

attributes #0 = { "target-features"="+neon" }
"""

function scan_block_neon!(codes::Ptr{UInt8}, lut::Ptr{UInt8}, ng::Int,
                          scale::Float32, bias::Float32, out::Ptr{Float32})
    Base.llvmcall((SCAN_IR_NEON, "scan_block"), Cvoid,
                  Tuple{Ptr{UInt8},Ptr{UInt8},Int,Float32,Float32,Ptr{Float32}},
                  codes, lut, ng, scale, bias, out)
    nothing
end

# Two queries per code pass: the same 32 code bytes and nibble indices are
# resolved against both queries' tables, so a pair shares the code reads.
const SCAN_PAIR2_IR_NEON = """
$_TBL1_DECL
define void @scan_pair2(ptr %codes, ptr %ta, ptr %tb, i64 %ng,
                        float %sa, float %ba, float %sb, float %bb,
                        ptr %oa, ptr %ob) #0 {
entry:
  br label %loop

loop:
  %g = phi i64 [ 0, %entry ], [ %gn, %cont ]
  %a0 = phi <8 x i16> [ zeroinitializer, %entry ], [ %a0c, %cont ]
  %a1 = phi <8 x i16> [ zeroinitializer, %entry ], [ %a1c, %cont ]
  %a2 = phi <8 x i16> [ zeroinitializer, %entry ], [ %a2c, %cont ]
  %a3 = phi <8 x i16> [ zeroinitializer, %entry ], [ %a3c, %cont ]
  %b0 = phi <8 x i16> [ zeroinitializer, %entry ], [ %b0c, %cont ]
  %b1 = phi <8 x i16> [ zeroinitializer, %entry ], [ %b1c, %cont ]
  %b2 = phi <8 x i16> [ zeroinitializer, %entry ], [ %b2c, %cont ]
  %b3 = phi <8 x i16> [ zeroinitializer, %entry ], [ %b3c, %cont ]
  %A0 = phi <8 x i32> [ zeroinitializer, %entry ], [ %A0c, %cont ]
  %A1 = phi <8 x i32> [ zeroinitializer, %entry ], [ %A1c, %cont ]
  %A2 = phi <8 x i32> [ zeroinitializer, %entry ], [ %A2c, %cont ]
  %A3 = phi <8 x i32> [ zeroinitializer, %entry ], [ %A3c, %cont ]
  %B0 = phi <8 x i32> [ zeroinitializer, %entry ], [ %B0c, %cont ]
  %B1 = phi <8 x i32> [ zeroinitializer, %entry ], [ %B1c, %cont ]
  %B2 = phi <8 x i32> [ zeroinitializer, %entry ], [ %B2c, %cont ]
  %B3 = phi <8 x i32> [ zeroinitializer, %entry ], [ %B3c, %cont ]
  %off = mul i64 %g, 32
  %cp = getelementptr i8, ptr %codes, i64 %off
  %tap = getelementptr i8, ptr %ta, i64 %off
  %tap2 = getelementptr i8, ptr %tap, i64 16
  %tbp = getelementptr i8, ptr %tb, i64 %off
  %tbp2 = getelementptr i8, ptr %tbp, i64 16
  %ha = load <16 x i8>, ptr %tap, align 1
  %la = load <16 x i8>, ptr %tap2, align 1
  %hb = load <16 x i8>, ptr %tbp, align 1
  %lb = load <16 x i8>, ptr %tbp2, align 1
  %v0 = load <16 x i8>, ptr %cp, align 1
  %hi0 = lshr <16 x i8> %v0, splat (i8 4)
  %lo0 = and <16 x i8> %v0, splat (i8 15)
  %hA0 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %ha, <16 x i8> %hi0)
  %lA0 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %la, <16 x i8> %lo0)
  %sA0 = add <16 x i8> %hA0, %lA0
  %hB0 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %hb, <16 x i8> %hi0)
  %lB0 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %lb, <16 x i8> %lo0)
  %sB0 = add <16 x i8> %hB0, %lB0
  %cp1 = getelementptr i8, ptr %cp, i64 16
  %v1 = load <16 x i8>, ptr %cp1, align 1
  %hi1 = lshr <16 x i8> %v1, splat (i8 4)
  %lo1 = and <16 x i8> %v1, splat (i8 15)
  %hA1 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %ha, <16 x i8> %hi1)
  %lA1 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %la, <16 x i8> %lo1)
  %sA1 = add <16 x i8> %hA1, %lA1
  %hB1 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %hb, <16 x i8> %hi1)
  %lB1 = call <16 x i8> @llvm.aarch64.neon.tbl1(<16 x i8> %lb, <16 x i8> %lo1)
  %sB1 = add <16 x i8> %hB1, %lB1
  %sA0lo = shufflevector <16 x i8> %sA0, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %sA0hi = shufflevector <16 x i8> %sA0, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %sA1lo = shufflevector <16 x i8> %sA1, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %sA1hi = shufflevector <16 x i8> %sA1, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %sB0lo = shufflevector <16 x i8> %sB0, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %sB0hi = shufflevector <16 x i8> %sB0, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %sB1lo = shufflevector <16 x i8> %sB1, <16 x i8> poison, <8 x i32> <$_LO8_MASK>
  %sB1hi = shufflevector <16 x i8> %sB1, <16 x i8> poison, <8 x i32> <$_HI8_MASK>
  %wA0 = zext <8 x i8> %sA0lo to <8 x i16>
  %wA1 = zext <8 x i8> %sA0hi to <8 x i16>
  %wA2 = zext <8 x i8> %sA1lo to <8 x i16>
  %wA3 = zext <8 x i8> %sA1hi to <8 x i16>
  %wB0 = zext <8 x i8> %sB0lo to <8 x i16>
  %wB1 = zext <8 x i8> %sB0hi to <8 x i16>
  %wB2 = zext <8 x i8> %sB1lo to <8 x i16>
  %wB3 = zext <8 x i8> %sB1hi to <8 x i16>
  %a0n = add <8 x i16> %a0, %wA0
  %a1n = add <8 x i16> %a1, %wA1
  %a2n = add <8 x i16> %a2, %wA2
  %a3n = add <8 x i16> %a3, %wA3
  %b0n = add <8 x i16> %b0, %wB0
  %b1n = add <8 x i16> %b1, %wB1
  %b2n = add <8 x i16> %b2, %wB2
  %b3n = add <8 x i16> %b3, %wB3
  %gn = add i64 %g, 1
  %dof = and i64 %gn, 255
  %doflush = icmp eq i64 %dof, 0
  br i1 %doflush, label %flush, label %cont

flush:
  %eA0 = zext <8 x i16> %a0n to <8 x i32>
  %eA1 = zext <8 x i16> %a1n to <8 x i32>
  %eA2 = zext <8 x i16> %a2n to <8 x i32>
  %eA3 = zext <8 x i16> %a3n to <8 x i32>
  %eB0 = zext <8 x i16> %b0n to <8 x i32>
  %eB1 = zext <8 x i16> %b1n to <8 x i32>
  %eB2 = zext <8 x i16> %b2n to <8 x i32>
  %eB3 = zext <8 x i16> %b3n to <8 x i32>
  %A0b = add <8 x i32> %A0, %eA0
  %A1b = add <8 x i32> %A1, %eA1
  %A2b = add <8 x i32> %A2, %eA2
  %A3b = add <8 x i32> %A3, %eA3
  %B0b = add <8 x i32> %B0, %eB0
  %B1b = add <8 x i32> %B1, %eB1
  %B2b = add <8 x i32> %B2, %eB2
  %B3b = add <8 x i32> %B3, %eB3
  br label %cont

cont:
  %A0c = phi <8 x i32> [ %A0b, %flush ], [ %A0, %loop ]
  %A1c = phi <8 x i32> [ %A1b, %flush ], [ %A1, %loop ]
  %A2c = phi <8 x i32> [ %A2b, %flush ], [ %A2, %loop ]
  %A3c = phi <8 x i32> [ %A3b, %flush ], [ %A3, %loop ]
  %B0c = phi <8 x i32> [ %B0b, %flush ], [ %B0, %loop ]
  %B1c = phi <8 x i32> [ %B1b, %flush ], [ %B1, %loop ]
  %B2c = phi <8 x i32> [ %B2b, %flush ], [ %B2, %loop ]
  %B3c = phi <8 x i32> [ %B3b, %flush ], [ %B3, %loop ]
  %a0c = phi <8 x i16> [ zeroinitializer, %flush ], [ %a0n, %loop ]
  %a1c = phi <8 x i16> [ zeroinitializer, %flush ], [ %a1n, %loop ]
  %a2c = phi <8 x i16> [ zeroinitializer, %flush ], [ %a2n, %loop ]
  %a3c = phi <8 x i16> [ zeroinitializer, %flush ], [ %a3n, %loop ]
  %b0c = phi <8 x i16> [ zeroinitializer, %flush ], [ %b0n, %loop ]
  %b1c = phi <8 x i16> [ zeroinitializer, %flush ], [ %b1n, %loop ]
  %b2c = phi <8 x i16> [ zeroinitializer, %flush ], [ %b2n, %loop ]
  %b3c = phi <8 x i16> [ zeroinitializer, %flush ], [ %b3n, %loop ]
  %done = icmp eq i64 %gn, %ng
  br i1 %done, label %fin, label %loop

fin:
  %feA0 = zext <8 x i16> %a0c to <8 x i32>
  %feA1 = zext <8 x i16> %a1c to <8 x i32>
  %feA2 = zext <8 x i16> %a2c to <8 x i32>
  %feA3 = zext <8 x i16> %a3c to <8 x i32>
  %feB0 = zext <8 x i16> %b0c to <8 x i32>
  %feB1 = zext <8 x i16> %b1c to <8 x i32>
  %feB2 = zext <8 x i16> %b2c to <8 x i32>
  %feB3 = zext <8 x i16> %b3c to <8 x i32>
  %FA0i = add <8 x i32> %A0c, %feA0
  %FA1i = add <8 x i32> %A1c, %feA1
  %FA2i = add <8 x i32> %A2c, %feA2
  %FA3i = add <8 x i32> %A3c, %feA3
  %FB0i = add <8 x i32> %B0c, %feB0
  %FB1i = add <8 x i32> %B1c, %feB1
  %FB2i = add <8 x i32> %B2c, %feB2
  %FB3i = add <8 x i32> %B3c, %feB3
  %fA0 = uitofp <8 x i32> %FA0i to <8 x float>
  %fA1 = uitofp <8 x i32> %FA1i to <8 x float>
  %fA2 = uitofp <8 x i32> %FA2i to <8 x float>
  %fA3 = uitofp <8 x i32> %FA3i to <8 x float>
  %fB0 = uitofp <8 x i32> %FB0i to <8 x float>
  %fB1 = uitofp <8 x i32> %FB1i to <8 x float>
  %fB2 = uitofp <8 x i32> %FB2i to <8 x float>
  %fB3 = uitofp <8 x i32> %FB3i to <8 x float>
  %sav = insertelement <8 x float> poison, float %sa, i32 0
  %savv = shufflevector <8 x float> %sav, <8 x float> poison, <8 x i32> zeroinitializer
  %bav = insertelement <8 x float> poison, float %ba, i32 0
  %bavv = shufflevector <8 x float> %bav, <8 x float> poison, <8 x i32> zeroinitializer
  %sbv = insertelement <8 x float> poison, float %sb, i32 0
  %sbvv = shufflevector <8 x float> %sbv, <8 x float> poison, <8 x i32> zeroinitializer
  %bbv = insertelement <8 x float> poison, float %bb, i32 0
  %bbvv = shufflevector <8 x float> %bbv, <8 x float> poison, <8 x i32> zeroinitializer
  %mA0 = fmul <8 x float> %fA0, %savv
  %mA1 = fmul <8 x float> %fA1, %savv
  %mA2 = fmul <8 x float> %fA2, %savv
  %mA3 = fmul <8 x float> %fA3, %savv
  %mB0 = fmul <8 x float> %fB0, %sbvv
  %mB1 = fmul <8 x float> %fB1, %sbvv
  %mB2 = fmul <8 x float> %fB2, %sbvv
  %mB3 = fmul <8 x float> %fB3, %sbvv
  %rA0 = fadd <8 x float> %mA0, %bavv
  %rA1 = fadd <8 x float> %mA1, %bavv
  %rA2 = fadd <8 x float> %mA2, %bavv
  %rA3 = fadd <8 x float> %mA3, %bavv
  %rB0 = fadd <8 x float> %mB0, %bbvv
  %rB1 = fadd <8 x float> %mB1, %bbvv
  %rB2 = fadd <8 x float> %mB2, %bbvv
  %rB3 = fadd <8 x float> %mB3, %bbvv
  store <8 x float> %rA0, ptr %oa, align 4
  %oa1 = getelementptr float, ptr %oa, i64 8
  store <8 x float> %rA1, ptr %oa1, align 4
  %oa2 = getelementptr float, ptr %oa, i64 16
  store <8 x float> %rA2, ptr %oa2, align 4
  %oa3 = getelementptr float, ptr %oa, i64 24
  store <8 x float> %rA3, ptr %oa3, align 4
  store <8 x float> %rB0, ptr %ob, align 4
  %ob1 = getelementptr float, ptr %ob, i64 8
  store <8 x float> %rB1, ptr %ob1, align 4
  %ob2 = getelementptr float, ptr %ob, i64 16
  store <8 x float> %rB2, ptr %ob2, align 4
  %ob3 = getelementptr float, ptr %ob, i64 24
  store <8 x float> %rB3, ptr %ob3, align 4
  ret void
}

attributes #0 = { "target-features"="+neon" }
"""

function scan_pair2_neon!(codes::Ptr{UInt8}, la::Ptr{UInt8}, lb::Ptr{UInt8},
                          ng::Int, sa::Float32, ba::Float32, sb::Float32,
                          bb::Float32, oa::Ptr{Float32}, ob::Ptr{Float32})
    Base.llvmcall((SCAN_PAIR2_IR_NEON, "scan_pair2"), Cvoid,
                  Tuple{Ptr{UInt8},Ptr{UInt8},Ptr{UInt8},Int,Float32,
                        Float32,Float32,Float32,Ptr{Float32},Ptr{Float32}},
                  codes, la, lb, ng, sa, ba, sb, bb, oa, ob)
    nothing
end
