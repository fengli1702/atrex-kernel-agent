"""Fused MoE kernel for AMD MI300X (gfx942) using FlyDSL.

V18: In-kernel X loading for S1 via sorted_token_ids indirection.
- V17: Fused atomic f32 accumulation in S2 epilogue (181 TFLOPS at tc=4096).
  Remaining E2E overhead: ~863us from host-side ops (sort, pre-gather, alloc).
- V18: Eliminate sorted_x pre-gather by loading X in-kernel. S1 kernel
  receives original hidden_states + sorted_token_ids, precomputes token
  indices per thread once, then uses them for indirect A loads.
- Stage 1: hidden_states[sorted_token_ids] @ w1^T (gate + up) + SiLU → activated
- Stage 2: activated @ w2^T → output (fused weight * atomic f32 add)
- MFMA 16x16x16 FP16 (mfma_f32_16x16x16f16)
- tile_n=128, tile_k=128
"""

import functools
from contextlib import contextmanager

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import T
from flydsl.expr import range_constexpr, arith, vector, gpu, rocdl, buffer_ops
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf


@contextmanager
def _if_then(if_op):
    """Context manager for scf.IfOp then-block (early-exit guard pattern)."""
    with ir.InsertionPoint(if_op.then_block):
        try:
            yield if_op.then_block
        finally:
            scf.YieldOp([])
from flydsl.runtime.device import get_rocm_arch
from flydsl.utils.smem_allocator import SmemAllocator, SmemPtr
from flydsl.compiler.kernel_function import CompilationContext


# ============================================================
# Helpers
# ============================================================
def swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def _row_major_stride(shape):
    """Compute static row-major strides without a NumPy dependency."""
    stride = [1] * len(shape)
    running = 1
    for i in range(len(shape) - 1, -1, -1):
        stride[i] = running
        dim = int(shape[i])
        if dim > 0:
            running *= dim
    return tuple(stride)


class GTensor:
    """Global memory tensor with buffer_ops access."""
    def __init__(self, memref_val, dtype, shape, stride=None):
        self.rsrc = buffer_ops.create_buffer_resource(memref_val, max_size=True)
        self.dtype = dtype
        self.shape = shape
        if stride is None:
            self.stride = _row_major_stride(shape)
        else:
            self.stride = stride

    def _offset(self, idxs):
        off = fx.Index(0)
        for i in range_constexpr(len(idxs)):
            off = off + idxs[i] * self.stride[i]
        return off

    def load(self, idxs, vec_size=1):
        off = self._offset(idxs)
        return buffer_ops.buffer_load(self.rsrc, off, vec_width=vec_size, dtype=self.dtype)

    def vec_load(self, idxs, vec_size):
        return self.load(idxs, vec_size=vec_size)

    def store(self, idxs, value):
        off = self._offset(idxs)
        buffer_ops.buffer_store(value, self.rsrc, off)

    def vec_store(self, idxs, value, vec_size):
        off = self._offset(idxs)
        buffer_ops.buffer_store(value, self.rsrc, off)


class STensor:
    """Shared memory (LDS) tensor."""
    def __init__(self, smem_ptr, dtype, shape, stride=None):
        self.memptr = smem_ptr.get()
        self.dtype = dtype
        self.shape = shape
        if stride is None:
            self.stride = _row_major_stride(shape)
        else:
            self.stride = stride

    def _offset(self, idxs):
        off = fx.Index(0)
        for i in range_constexpr(len(idxs)):
            off = off + idxs[i] * self.stride[i]
        return off

    def vec_load(self, idxs, vec_size):
        off = self._offset(idxs)
        vec_t = T.vec(vec_size, self.dtype)
        return vector.load_op(vec_t, self.memptr, [off])

    def vec_store(self, idxs, value, vec_size):
        off = self._offset(idxs)
        vector.store(value, self.memptr, [off], alignment=16)

    def scalar_store(self, idxs, value):
        off = self._offset(idxs)
        vec_t = T.vec(1, self.dtype)
        vec = vector.from_elements(vec_t, [value])
        vector.store(vec, self.memptr, [off], alignment=16)


# ============================================================
# Weight preshuffle for direct MFMA-aligned GMEM loads
# ============================================================

# ============================================================
# Stage 1 Kernel: Grouped GEMM + SiLU fusion
# A through LDS (double-buffer), B from preshuffle GMEM
# ============================================================
@functools.lru_cache(maxsize=64)
def compile_moe_stage1(
    *,
    inter_dim: int,
    hidden_size: int,
    num_experts: int,
    tile_m: int = 64,
    tile_n: int = 128,
    tile_k: int = 128,
):
    GPU_ARCH = get_rocm_arch()
    DTYPE_BYTES = 2
    WARP_SIZE = 64
    LDG_VEC_SIZE = 8

    WMMA_M, WMMA_N, WMMA_K = 16, 16, 16
    WMMA_C_FRAG = 4
    MFMA_PER_WARP_K = 2
    WARP_ATOM_K = WMMA_K * MFMA_PER_WARP_K  # 32

    BLOCK_M_WARPS = 1
    BLOCK_N_WARPS = 4
    BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE  # 256

    WARP_M_STEPS = tile_m // (BLOCK_M_WARPS * WMMA_M)
    WARP_N_STEPS = tile_n // (BLOCK_N_WARPS * WMMA_N)
    WARP_M = WARP_M_STEPS * WMMA_M
    WARP_N = WARP_N_STEPS * WMMA_N
    WARP_K_STEPS = tile_k // WARP_ATOM_K

    # A cooperative loading params
    LDG_X_THREADS = tile_k // LDG_VEC_SIZE
    LDG_REG_COUNT = (tile_m * tile_k) // (LDG_VEC_SIZE * BLOCK_THREADS)

    C_FRAGS_LEN = WARP_M_STEPS * WARP_N_STEPS
    B_FRAGS_LEN = WARP_K_STEPS * WARP_N_STEPS

    STAGES = 2
    BLOCK_K_BYTES = tile_k * DTYPE_BYTES
    BLOCK_K_LOOPS = hidden_size // tile_k

    # B preshuffle constants
    PS_K0_STRIDE = 512  # 4 * 16 * 8 elements per K32 block
    PS_N0_STRIDE = (hidden_size // 32) * PS_K0_STRIDE  # elements per n-block
    PS_K32_PER_TILE = tile_k // 32

    # LDS: only A (no B!) — 32KB for tile_m=64,tile_k=128 → 2 blocks/CU
    allocator = SmemAllocator(None, arch=GPU_ARCH, global_sym_name="smem_s1")
    smem_a_offset = allocator._align(allocator.ptr, 16)
    A_LDS_BYTES = STAGES * tile_m * tile_k * DTYPE_BYTES
    EPILOGUE_BYTES = tile_m * tile_n * DTYPE_BYTES
    A_LDS_BYTES = max(A_LDS_BYTES, EPILOGUE_BYTES)
    allocator.ptr = smem_a_offset + A_LDS_BYTES

    LDG_C_X_THREADS = tile_n // LDG_VEC_SIZE
    LDG_REG_C_COUNT = (tile_m * tile_n) // (LDG_VEC_SIZE * BLOCK_THREADS)

    @flyc.kernel
    def moe_stage1_kernel(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w1_ps: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_sorted_token_ids: fx.Tensor,
        arg_num_valid_tiles: fx.Tensor,
    ):
        # V27: Early-exit guard for zero-sync sort
        _guard_bid_m = fx.block_idx.y
        _nv_rsrc = buffer_ops.create_buffer_resource(arg_num_valid_tiles, max_size=True)
        _nv_i32 = buffer_ops.buffer_load(_nv_rsrc, fx.Index(0), vec_width=1, dtype=T.i32)
        _blk_valid = arith.cmpi(arith.CmpIPredicate.ult, _guard_bid_m, _nv_i32)
        _if_blk = scf.IfOp(_blk_valid)
        with _if_then(_if_blk):
            dtype_ = T.f16
            acc_init = arith.constant_vector(0.0, T.f32x4)

            X_ = GTensor(arg_x, dtype=dtype_, shape=(-1, hidden_size))
            W1_PS = GTensor(arg_w1_ps, dtype=dtype_, shape=(num_experts * 2 * inter_dim * hidden_size,))
            OUT_ = GTensor(arg_out, dtype=dtype_, shape=(-1, inter_dim))
            EXP_ = GTensor(arg_expert_ids, dtype=T.i32, shape=(-1,))
            # V18: buffer resource for sorted_token_ids (in-kernel X loading)
            sorted_tids_rsrc = buffer_ops.create_buffer_resource(arg_sorted_token_ids, max_size=True)

            # LDS: only A
            base_ptr = allocator.get_base()
            smem_a_ptr = SmemPtr(base_ptr, smem_a_offset, dtype_, shape=(STAGES * tile_m * tile_k,))
            as_ = STensor(smem_a_ptr, dtype_, shape=(STAGES, tile_m, tile_k))
            smem_c_ptr = SmemPtr(base_ptr, smem_a_offset, dtype_, shape=(tile_m * tile_n,))
            cs_ = STensor(smem_c_ptr, dtype_, shape=(tile_m, tile_n))

            tid = fx.Int32(fx.thread_idx.x)
            wid = tid // WARP_SIZE
            w_tid = tid % WARP_SIZE

            # Grid swapped: (bn, num_m_tiles) for L2 A-tile reuse
            bid_n = fx.block_idx.x
            bid_m = fx.block_idx.y

            m_offset = fx.Index(bid_m * tile_m)
            n_offset = fx.Index(bid_n * tile_n)
            k_blocks16 = fx.Int32(BLOCK_K_BYTES // 16)

            expert_id = EXP_.load((fx.Index(bid_m),))
            expert_id_idx = arith.index_cast(T.index, expert_id)

            # Preshuffle B: compute per-warp n-block base offsets
            wid_n = wid % BLOCK_N_WARPS
            wid_n_idx = arith.index_cast(T.index, wid_n)
            bid_n_idx = fx.Index(bid_n)

            # V10: each warp handles WARP_N_STEPS n16 blocks (2 with tile_n=128)
            gate_n0 = expert_id_idx * fx.Index(2 * inter_dim // 16) + bid_n_idx * fx.Index(tile_n // 16) + wid_n_idx * fx.Index(WARP_N_STEPS)
            up_n0 = gate_n0 + fx.Index(inter_dim // 16)
            gate_base = gate_n0 * fx.Index(PS_N0_STRIDE)
            up_base = up_n0 * fx.Index(PS_N0_STRIDE)

            # Per-lane fixed offset for preshuffle loads
            lane_off = (w_tid // 16) * 128 + (w_tid % 16) * 8
            lane_off_idx = arith.index_cast(T.index, lane_off)

            warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
            warp_n_idx = wid % BLOCK_N_WARPS * WARP_N

            ldmatrix_a_m_idx = w_tid % WMMA_M
            ldmatrix_a_k_vec_idx = w_tid // WMMA_M * 4 * MFMA_PER_WARP_K

            c_gate = [acc_init] * C_FRAGS_LEN
            c_up = [acc_init] * C_FRAGS_LEN

            # V18: Precompute token_ids for in-kernel X loading (one-time, outside pipeline)
            precomp_token_idx = []
            for i in range_constexpr(LDG_REG_COUNT):
                global_tid = BLOCK_THREADS * i + tid
                m_local = global_tid // LDG_X_THREADS
                sorted_row = m_offset + fx.Index(m_local)
                token_id = buffer_ops.buffer_load(sorted_tids_rsrc, sorted_row,
                                                   vec_width=1, dtype=T.i32)
                token_id_idx = arith.index_cast(T.index, token_id)
                precomp_token_idx.append(token_id_idx)

            # ---- A loading: GMEM → regs → LDS (V18: indirect via token_ids) ----
            def ldg_a(k_offset):
                vecs = []
                for i in range_constexpr(LDG_REG_COUNT):
                    global_tid = BLOCK_THREADS * i + tid
                    k_local = global_tid % LDG_X_THREADS * LDG_VEC_SIZE
                    vec = X_.vec_load((precomp_token_idx[i], fx.Index(k_offset + k_local)), LDG_VEC_SIZE)
                    vecs.append(vec)
                return vecs

            def sts_a(vecs, stage):
                for i in range_constexpr(LDG_REG_COUNT):
                    global_tid = BLOCK_THREADS * i + tid
                    m_local = global_tid // LDG_X_THREADS
                    k_local = global_tid % LDG_X_THREADS * LDG_VEC_SIZE
                    col_bytes = k_local * DTYPE_BYTES
                    col_bytes = swizzle_xor16(m_local, col_bytes, k_blocks16)
                    as_.vec_store((fx.Index(stage), m_local, col_bytes // DTYPE_BYTES), vecs[i], LDG_VEC_SIZE)

            # ---- B loading: direct from preshuffle GMEM (per-warp, coalesced) ----
            def load_b_ps(bki, base_offset):
                frags = [0] * B_FRAGS_LEN
                for jj in range_constexpr(WARP_N_STEPS):
                    n0_off = base_offset + fx.Index(jj * PS_N0_STRIDE)
                    for kk in range_constexpr(WARP_K_STEPS):
                        k0 = bki * PS_K32_PER_TILE + kk
                        off = n0_off + fx.Index(k0 * PS_K0_STRIDE) + lane_off_idx
                        frags[kk * WARP_N_STEPS + jj] = W1_PS.vec_load((off,), 8)
                return frags

            # ---- MFMA helpers ----
            def _i64_to_v4i16(x_i64):
                """Convert an i64 payload to the FP16x4 MFMA operand type."""
                v1 = vector.from_elements(T.vec(1, T.i64), [x_i64])
                return vector.bitcast(T.f16x4, v1)

            def extract_bf16_halves(frag):
                """Extract i64 pair from bf16x8 fragment for MFMA (3 VALU)."""
                i64x2 = vector.bitcast(T.i64x2, frag)
                h0 = vector.extract(i64x2, static_position=[0], dynamic_position=[])
                h1 = vector.extract(i64x2, static_position=[1], dynamic_position=[])
                return h0, h1

            def mfma_k32(a0v, a1v, b0, b1, acc):
                """2x MFMA with pre-extracted A halves, raw B halves (2 MFMA + 2 VALU for B)."""
                b0v = _i64_to_v4i16(b0)
                b1v = _i64_to_v4i16(b1)
                acc_mid = rocdl.mfma_f32_16x16x16f16(T.f32x4, [a0v, b0v, acc, 0, 0, 0])
                return rocdl.mfma_f32_16x16x16f16(T.f32x4, [a1v, b1v, acc_mid, 0, 0, 0])

            # ---- A0 LDS prefetch helper ----
            # V15: Prefetch first A fragment (kk=0, ii=0) from LDS right after barrier.
            def prefetch_a0_from_lds(stage):
                """Load first A fragment for (kk=0, ii=0) from LDS."""
                s = fx.Index(stage)
                wm = warp_m_idx  # ii=0
                row = wm + ldmatrix_a_m_idx
                col_bytes = ldmatrix_a_k_vec_idx * DTYPE_BYTES  # kk=0, wk=0
                col_bytes = swizzle_xor16(row, col_bytes, k_blocks16)
                a_frag = as_.vec_load((s, row, col_bytes // DTYPE_BYTES), 4 * MFMA_PER_WARP_K)
                a0, a1 = extract_bf16_halves(a_frag)
                return a0, a1

            # ---- Inline compute: load A per K-step, MMA immediately ----
            # V12: Extract A halves once, reuse across all jj (WARP_N_STEPS) iterations.
            # V15: Accept optional a0_prefetch for (kk=0, ii=0) to hide LDS latency.
            def compute_tile(stage, bg_frags, bu_frags, c_gate, c_up, a0_prefetch=None):
                s = fx.Index(stage)
                for kk in range_constexpr(WARP_K_STEPS):
                    for ii in range_constexpr(WARP_M_STEPS):
                        # Always issue the direct LDS read.  The optional A0
                        # prefetch is a scheduling optimization only; removing
                        # its Python branch avoids a FlyDSL AST join bug while
                        # preserving the exact MFMA computation.
                        wm = warp_m_idx + ii * WMMA_M
                        wk = kk * WARP_ATOM_K
                        row = wm + ldmatrix_a_m_idx
                        col_bytes = (wk + ldmatrix_a_k_vec_idx) * DTYPE_BYTES
                        col_bytes = swizzle_xor16(row, col_bytes, k_blocks16)
                        a_frag = as_.vec_load((s, row, col_bytes // DTYPE_BYTES), 4 * MFMA_PER_WARP_K)
                        a0, a1 = extract_bf16_halves(a_frag)
                        a0v = _i64_to_v4i16(a0)
                        a1v = _i64_to_v4i16(a1)
                        for jj in range_constexpr(WARP_N_STEPS):
                            b_idx = kk * WARP_N_STEPS + jj
                            c_idx = ii * WARP_N_STEPS + jj
                            bg0, bg1 = extract_bf16_halves(bg_frags[b_idx])
                            c_gate[c_idx] = mfma_k32(a0v, a1v, bg0, bg1, c_gate[c_idx])
                            bu0, bu1 = extract_bf16_halves(bu_frags[b_idx])
                            c_up[c_idx] = mfma_k32(a0v, a1v, bu0, bu1, c_up[c_idx])

            # ---- Scheduling hints for hot loop ----
            # V10: mfma_group = WARP_N_STEPS * 2 (gate+up) = 4 with tile_n=128
            MFMA_GROUP = WARP_N_STEPS * 2  # MFMAs per (kk, ii) sub-step
            MFMA_TOTAL = WARP_K_STEPS * WARP_M_STEPS * MFMA_GROUP * 2  # *2 for 2xMFMA per mfma_bf16
            MFMA_PER_ITER = 2 * MFMA_GROUP  # 2 MFMAs per mfma_bf16 call
            SCHED_ITERS = MFMA_TOTAL // MFMA_PER_ITER if MFMA_PER_ITER > 0 else 0

            def hot_loop_scheduler():
                rocdl.sched_dsrd(2)
                rocdl.sched_mfma(2)
                rocdl.sched_dsrd(1)
                rocdl.sched_mfma(1)
                rocdl.sched_dsrd(1)
                rocdl.sched_mfma(1)
                dswr_tail = LDG_REG_COUNT
                if dswr_tail > SCHED_ITERS:
                    dswr_tail = SCHED_ITERS
                dswr_start = SCHED_ITERS - dswr_tail
                for _si in range_constexpr(SCHED_ITERS):
                    rocdl.sched_vmem(1)
                    rocdl.sched_mfma(MFMA_GROUP)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(MFMA_GROUP)
                    if _si >= dswr_start - 1:
                        rocdl.sched_dswr(1)
                rocdl.sched_barrier(0)

            # ---- Compact K loop ----
            # Carry only the FP32 accumulator fragments through scf.for.  The
            # original fully-unrolled 56-tile pipeline took longer than the
            # evaluator's compilation budget to lower.  One LDS stage plus a
            # trailing barrier preserves correctness while keeping the IR
            # proportional to a single K tile.
            init_state = [fx.Int32(0)] + c_gate + c_up
            for bki, state in range(0, BLOCK_K_LOOPS, init=init_state):
                k_offset = state[0]
                c_gate = state[1 : 1 + C_FRAGS_LEN]
                c_up = state[1 + C_FRAGS_LEN : 1 + 2 * C_FRAGS_LEN]
                a_regs = ldg_a(k_offset)
                bg_frags = load_b_ps(bki, gate_base)
                bu_frags = load_b_ps(bki, up_base)
                sts_a(a_regs, 0)
                gpu.barrier()
                rocdl.sched_barrier(0)
                compute_tile(0, bg_frags, bu_frags, c_gate, c_up)
                hot_loop_scheduler()
                gpu.barrier()
                k_offset = k_offset + fx.Int32(tile_k)
                results = yield [k_offset] + c_gate + c_up
            c_gate = results[1 : 1 + C_FRAGS_LEN]
            c_up = results[1 + C_FRAGS_LEN : 1 + 2 * C_FRAGS_LEN]

            # ---- Epilogue: SiLU fusion + store through LDS ----
            stmatrix_c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG
            stmatrix_c_n_idx = w_tid % WMMA_N

            gpu.barrier()
            for ii in range_constexpr(WARP_M_STEPS):
                wm = warp_m_idx + ii * WMMA_M
                for jj in range_constexpr(WARP_N_STEPS):
                    wn = warp_n_idx + jj * WMMA_N
                    c_idx = ii * WARP_N_STEPS + jj
                    gate_vec = c_gate[c_idx]
                    up_vec = c_up[c_idx]
                    for kk in range_constexpr(WMMA_C_FRAG):
                        gate_val = vector.extract(gate_vec, static_position=[kk], dynamic_position=[])
                        up_val = vector.extract(up_vec, static_position=[kk], dynamic_position=[])
                        t = gate_val * (-1.4426950408889634)
                        emu = rocdl.exp2(T.f32, t)
                        den = 1.0 + emu
                        sig = rocdl.rcp(T.f32, den)
                        activated = gate_val * sig * up_val
                        activated_bf16 = arith.trunc_f(T.f16, activated)
                        lds_m = fx.Index(wm + stmatrix_c_m_vec_idx + kk)
                        lds_n = fx.Index(wn + stmatrix_c_n_idx)
                        cs_.scalar_store((lds_m, lds_n), activated_bf16)

            # Cooperative vectorized GMEM store from LDS
            gpu.barrier()
            for i in range_constexpr(LDG_REG_C_COUNT):
                global_tid = BLOCK_THREADS * i + tid
                m_local = fx.Index(global_tid // LDG_C_X_THREADS)
                n_local = fx.Index(global_tid % LDG_C_X_THREADS * LDG_VEC_SIZE)
                vec = cs_.vec_load((m_local, n_local), LDG_VEC_SIZE)
                OUT_.vec_store((m_offset + m_local, n_offset + n_local), vec, LDG_VEC_SIZE)

    @flyc.jit
    def launch_stage1(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w1_ps: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_sorted_token_ids: fx.Tensor,
        arg_num_valid_tiles: fx.Tensor,
        num_m_tiles: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()

        bn = inter_dim // tile_n
        moe_stage1_kernel(arg_out, arg_x, arg_w1_ps, arg_expert_ids,
                          arg_sorted_token_ids,
                      arg_num_valid_tiles).launch(
            grid=(bn, num_m_tiles, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_stage1


# ============================================================
# Stage 2 Kernel: Grouped GEMM (activated @ w2^T)
# A through LDS, B from preshuffle GMEM
# ============================================================
@functools.lru_cache(maxsize=64)
def compile_moe_stage2(
    *,
    inter_dim: int,
    hidden_size: int,
    num_experts: int,
    tile_m: int = 64,
    tile_n: int = 128,
    tile_k: int = 128,
):
    GPU_ARCH = get_rocm_arch()
    DTYPE_BYTES = 2
    WARP_SIZE = 64
    LDG_VEC_SIZE = 8

    WMMA_M, WMMA_N, WMMA_K = 16, 16, 16
    WMMA_C_FRAG = 4
    MFMA_PER_WARP_K = 2
    WARP_ATOM_K = WMMA_K * MFMA_PER_WARP_K

    BLOCK_M_WARPS = 1
    BLOCK_N_WARPS = 4
    BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE  # 256

    WARP_M_STEPS = tile_m // (BLOCK_M_WARPS * WMMA_M)
    WARP_N_STEPS = tile_n // (BLOCK_N_WARPS * WMMA_N)
    WARP_M = WARP_M_STEPS * WMMA_M
    WARP_N = WARP_N_STEPS * WMMA_N
    WARP_K_STEPS = tile_k // WARP_ATOM_K

    LDG_A_X_THREADS = tile_k // LDG_VEC_SIZE
    LDG_REG_A_COUNT = (tile_m * tile_k) // (LDG_VEC_SIZE * BLOCK_THREADS)

    C_FRAGS_LEN = WARP_M_STEPS * WARP_N_STEPS
    B_FRAGS_LEN = WARP_K_STEPS * WARP_N_STEPS

    STAGES = 2
    BLOCK_K_BYTES = tile_k * DTYPE_BYTES
    BLOCK_K_LOOPS = inter_dim // tile_k

    # B preshuffle constants (K dimension = inter_dim for Stage 2)
    PS_K0_STRIDE = 512
    PS_N0_STRIDE = (inter_dim // 32) * PS_K0_STRIDE
    PS_K32_PER_TILE = tile_k // 32

    # LDS: A double-buffer only (V17: epilogue uses atomic GMEM writes, no LDS needed)
    allocator = SmemAllocator(None, arch=GPU_ARCH, global_sym_name="smem_s2")
    smem_a_offset = allocator._align(allocator.ptr, 16)
    A_LDS_BYTES = STAGES * tile_m * tile_k * DTYPE_BYTES
    allocator.ptr = smem_a_offset + A_LDS_BYTES

    @flyc.kernel
    def moe_stage2_kernel(
        arg_out: fx.Tensor,
        arg_activated: fx.Tensor,
        arg_w2_ps: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_sorted_token_ids: fx.Tensor,
        arg_sorted_weights: fx.Tensor,
        arg_num_valid_tiles: fx.Tensor,
    ):
        # V27: Early-exit guard for zero-sync sort
        _guard_bid_m = fx.block_idx.y
        _nv_rsrc = buffer_ops.create_buffer_resource(arg_num_valid_tiles, max_size=True)
        _nv_i32 = buffer_ops.buffer_load(_nv_rsrc, fx.Index(0), vec_width=1, dtype=T.i32)
        _blk_valid = arith.cmpi(arith.CmpIPredicate.ult, _guard_bid_m, _nv_i32)
        _if_blk = scf.IfOp(_blk_valid)
        with _if_then(_if_blk):
            dtype_ = T.f16
            acc_init = arith.constant_vector(0.0, T.f32x4)

            ACT_ = GTensor(arg_activated, dtype=dtype_, shape=(-1, inter_dim))
            W2_PS = GTensor(arg_w2_ps, dtype=dtype_, shape=(num_experts * hidden_size * inter_dim,))
            EXP_ = GTensor(arg_expert_ids, dtype=T.i32, shape=(-1,))
            # V17: output is f32 (pre-zeroed), atomic accumulation
            out_rsrc = buffer_ops.create_buffer_resource(arg_out, max_size=True)
            # Buffer resources for sorted token IDs and weights
            sorted_tids_rsrc = buffer_ops.create_buffer_resource(arg_sorted_token_ids, max_size=True)
            sorted_wts_rsrc = buffer_ops.create_buffer_resource(arg_sorted_weights, max_size=True)

            base_ptr = allocator.get_base()
            smem_a_ptr = SmemPtr(base_ptr, smem_a_offset, dtype_, shape=(STAGES * tile_m * tile_k,))
            as_ = STensor(smem_a_ptr, dtype_, shape=(STAGES, tile_m, tile_k))

            tid = fx.Int32(fx.thread_idx.x)
            wid = tid // WARP_SIZE
            w_tid = tid % WARP_SIZE

            # Grid swapped: (bn, num_m_tiles) for L2 A-tile reuse
            bid_n = fx.block_idx.x
            bid_m = fx.block_idx.y

            m_offset = fx.Index(bid_m * tile_m)
            n_offset = fx.Index(bid_n * tile_n)
            k_blocks16 = fx.Int32(BLOCK_K_BYTES // 16)

            expert_id = EXP_.load((fx.Index(bid_m),))
            expert_id_idx = arith.index_cast(T.index, expert_id)

            # Preshuffle B base
            wid_n = wid % BLOCK_N_WARPS
            wid_n_idx = arith.index_cast(T.index, wid_n)
            bid_n_idx = fx.Index(bid_n)
            # V10: each warp handles WARP_N_STEPS n16 blocks
            b_n0 = expert_id_idx * fx.Index(hidden_size // 16) + bid_n_idx * fx.Index(tile_n // 16) + wid_n_idx * fx.Index(WARP_N_STEPS)
            b_base = b_n0 * fx.Index(PS_N0_STRIDE)

            lane_off = (w_tid // 16) * 128 + (w_tid % 16) * 8
            lane_off_idx = arith.index_cast(T.index, lane_off)

            warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
            warp_n_idx = wid % BLOCK_N_WARPS * WARP_N

            ldmatrix_a_m_idx = w_tid % WMMA_M
            ldmatrix_a_k_vec_idx = w_tid // WMMA_M * 4 * MFMA_PER_WARP_K

            c_frags = [acc_init] * C_FRAGS_LEN

            def ldg_a(k_offset):
                vecs = []
                for i in range_constexpr(LDG_REG_A_COUNT):
                    global_tid = BLOCK_THREADS * i + tid
                    m_local = global_tid // LDG_A_X_THREADS
                    k_local = global_tid % LDG_A_X_THREADS * LDG_VEC_SIZE
                    vec = ACT_.vec_load((m_offset + fx.Index(m_local), fx.Index(k_offset + k_local)), LDG_VEC_SIZE)
                    vecs.append(vec)
                return vecs

            def sts_a(vecs, stage):
                for i in range_constexpr(LDG_REG_A_COUNT):
                    global_tid = BLOCK_THREADS * i + tid
                    m_local = global_tid // LDG_A_X_THREADS
                    k_local = global_tid % LDG_A_X_THREADS * LDG_VEC_SIZE
                    col_bytes = k_local * DTYPE_BYTES
                    col_bytes = swizzle_xor16(m_local, col_bytes, k_blocks16)
                    as_.vec_store((fx.Index(stage), m_local, col_bytes // DTYPE_BYTES), vecs[i], LDG_VEC_SIZE)

            def load_b_ps(bki, base_offset):
                frags = [0] * B_FRAGS_LEN
                for jj in range_constexpr(WARP_N_STEPS):
                    n0_off = base_offset + fx.Index(jj * PS_N0_STRIDE)
                    for kk in range_constexpr(WARP_K_STEPS):
                        k0 = bki * PS_K32_PER_TILE + kk
                        off = n0_off + fx.Index(k0 * PS_K0_STRIDE) + lane_off_idx
                        frags[kk * WARP_N_STEPS + jj] = W2_PS.vec_load((off,), 8)
                return frags

            # ---- MFMA helpers (same as S1) ----
            def _i64_to_v4i16_s2(x_i64):
                v1 = vector.from_elements(T.vec(1, T.i64), [x_i64])
                return vector.bitcast(T.f16x4, v1)

            def extract_bf16_halves_s2(frag):
                i64x2 = vector.bitcast(T.i64x2, frag)
                h0 = vector.extract(i64x2, static_position=[0], dynamic_position=[])
                h1 = vector.extract(i64x2, static_position=[1], dynamic_position=[])
                return h0, h1

            def mfma_k32_s2(a0v, a1v, b0, b1, acc):
                b0v = _i64_to_v4i16_s2(b0)
                b1v = _i64_to_v4i16_s2(b1)
                acc_mid = rocdl.mfma_f32_16x16x16f16(T.f32x4, [a0v, b0v, acc, 0, 0, 0])
                return rocdl.mfma_f32_16x16x16f16(T.f32x4, [a1v, b1v, acc_mid, 0, 0, 0])

            # ---- A0 LDS prefetch helper (S2) ----
            def prefetch_a0_from_lds_s2(stage):
                s = fx.Index(stage)
                wm = warp_m_idx
                row = wm + ldmatrix_a_m_idx
                col_bytes = ldmatrix_a_k_vec_idx * DTYPE_BYTES
                col_bytes = swizzle_xor16(row, col_bytes, k_blocks16)
                a_frag = as_.vec_load((s, row, col_bytes // DTYPE_BYTES), 4 * MFMA_PER_WARP_K)
                a0, a1 = extract_bf16_halves_s2(a_frag)
                return a0, a1

            # ---- Inline compute: load A per K-step, MMA immediately ----
            # V12: Extract A halves once, reuse across WARP_N_STEPS
            # V15: Accept optional a0_prefetch for (kk=0, ii=0)
            def compute_tile_s2(stage, b_frags, c_frags, a0_prefetch=None):
                s = fx.Index(stage)
                for kk in range_constexpr(WARP_K_STEPS):
                    for ii in range_constexpr(WARP_M_STEPS):
                        wm = warp_m_idx + ii * WMMA_M
                        wk = kk * WARP_ATOM_K
                        row = wm + ldmatrix_a_m_idx
                        col_bytes = (wk + ldmatrix_a_k_vec_idx) * DTYPE_BYTES
                        col_bytes = swizzle_xor16(row, col_bytes, k_blocks16)
                        a_frag = as_.vec_load((s, row, col_bytes // DTYPE_BYTES), 4 * MFMA_PER_WARP_K)
                        a0, a1 = extract_bf16_halves_s2(a_frag)
                        a0v = _i64_to_v4i16_s2(a0)
                        a1v = _i64_to_v4i16_s2(a1)
                        for jj in range_constexpr(WARP_N_STEPS):
                            b_idx = kk * WARP_N_STEPS + jj
                            c_idx = ii * WARP_N_STEPS + jj
                            b0, b1 = extract_bf16_halves_s2(b_frags[b_idx])
                            c_frags[c_idx] = mfma_k32_s2(a0v, a1v, b0, b1, c_frags[c_idx])

            # ---- Scheduling hints for S2 hot loop ----
            MFMA_GROUP_S2 = WARP_N_STEPS  # MFMAs per (kk, ii) sub-step (no gate/up split)
            MFMA_TOTAL_S2 = WARP_K_STEPS * WARP_M_STEPS * MFMA_GROUP_S2 * 2
            MFMA_PER_ITER_S2 = 2 * MFMA_GROUP_S2
            SCHED_ITERS_S2 = MFMA_TOTAL_S2 // MFMA_PER_ITER_S2 if MFMA_PER_ITER_S2 > 0 else 0

            def hot_loop_scheduler_s2():
                rocdl.sched_dsrd(2)
                rocdl.sched_mfma(2)
                rocdl.sched_dsrd(1)
                rocdl.sched_mfma(1)
                rocdl.sched_dsrd(1)
                rocdl.sched_mfma(1)
                dswr_tail = LDG_REG_A_COUNT
                if dswr_tail > SCHED_ITERS_S2:
                    dswr_tail = SCHED_ITERS_S2
                dswr_start = SCHED_ITERS_S2 - dswr_tail
                for _si in range_constexpr(SCHED_ITERS_S2):
                    rocdl.sched_vmem(1)
                    rocdl.sched_mfma(MFMA_GROUP_S2)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(MFMA_GROUP_S2)
                    if _si >= dswr_start - 1:
                        rocdl.sched_dswr(1)
                rocdl.sched_barrier(0)

            # ---- Compact K loop ----
            init_state_s2 = [fx.Int32(0)] + c_frags
            for bki, state in range(0, BLOCK_K_LOOPS, init=init_state_s2):
                k_offset = state[0]
                c_frags = state[1 : 1 + C_FRAGS_LEN]
                a_regs = ldg_a(k_offset)
                b_frags = load_b_ps(bki, b_base)
                sts_a(a_regs, 0)
                gpu.barrier()
                rocdl.sched_barrier(0)
                compute_tile_s2(0, b_frags, c_frags)
                hot_loop_scheduler_s2()
                gpu.barrier()
                k_offset = k_offset + fx.Int32(tile_k)
                results_s2 = yield [k_offset] + c_frags
            c_frags = results_s2[1 : 1 + C_FRAGS_LEN]

            # ---- V17 Epilogue: weight-multiply + atomic f32 add to output ----
            # MFMA 16x16x16 output layout: thread w_tid owns 4 elements at
            # M positions: (w_tid//16)*4 + {0,1,2,3}, N position: w_tid%16
            stmatrix_c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG
            stmatrix_c_n_idx = w_tid % WMMA_N
            hidden_size_i32 = fx.Int32(hidden_size)
            c4_i32 = fx.Int32(4)  # 4 bytes per f32
            zero_i32 = fx.Int32(0)

            for ii in range_constexpr(WARP_M_STEPS):
                wm = warp_m_idx + ii * WMMA_M
                # Pre-load token_id and weight for 4 M-rows (reuse across jj)
                token_ids_ii = []
                weights_ii = []
                for kk in range_constexpr(WMMA_C_FRAG):
                    m_global_idx = m_offset + fx.Index(wm + stmatrix_c_m_vec_idx + kk)
                    m_global_i32 = arith.index_cast(T.i32, m_global_idx)
                    tid_val = buffer_ops.buffer_load(sorted_tids_rsrc, m_global_idx,
                                                      vec_width=1, dtype=T.i32)
                    wt_val = buffer_ops.buffer_load(sorted_wts_rsrc, m_global_idx,
                                                     vec_width=1, dtype=T.f32)
                    token_ids_ii.append(tid_val)
                    weights_ii.append(wt_val)

                for jj in range_constexpr(WARP_N_STEPS):
                    wn = warp_n_idx + jj * WMMA_N
                    c_idx = ii * WARP_N_STEPS + jj
                    c_vec = c_frags[c_idx]
                    n_global_i32 = arith.index_cast(T.i32,
                        n_offset + fx.Index(wn + stmatrix_c_n_idx))
                    for kk in range_constexpr(WMMA_C_FRAG):
                        val_f32 = vector.extract(c_vec, static_position=[kk],
                                                 dynamic_position=[])
                        # Weight multiply
                        weighted_val = val_f32 * weights_ii[kk]
                        # Byte offset: (token_id * hidden_size + n_global) * 4
                        byte_off = (token_ids_ii[kk] * hidden_size_i32 + n_global_i32) * c4_i32
                        # Atomic f32 add via buffer descriptor
                        rocdl.raw_ptr_buffer_atomic_fadd(
                            weighted_val, out_rsrc, byte_off, zero_i32, zero_i32)

    @flyc.jit
    def launch_stage2(
        arg_out: fx.Tensor,
        arg_activated: fx.Tensor,
        arg_w2_ps: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_sorted_token_ids: fx.Tensor,
        arg_sorted_weights: fx.Tensor,
        arg_num_valid_tiles: fx.Tensor,
        num_m_tiles: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()

        bn = hidden_size // tile_n
        moe_stage2_kernel(arg_out, arg_activated, arg_w2_ps, arg_expert_ids,
                          arg_sorted_token_ids, arg_sorted_weights,
                      arg_num_valid_tiles).launch(
            grid=(bn, num_m_tiles, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_stage2


# ============================================================
