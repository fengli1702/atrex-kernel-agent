"""Production FlyDSL V0 baseline for Lumen Table2 block-scaled FP8 MoE.

The PyTorch surface below is allocation and launch plumbing only.  Every value
transformation in the runtime path is performed by candidate-owned FlyDSL
kernels: route dispatch, block-scale dequantization/preshuffle, the fused
expert stage, weighted FP32 combine, and the final BF16 cast.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

import torch
import torch.nn as nn

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, buffer_ops, gpu, range_constexpr, rocdl, vector
from flydsl.expr.arith import ArithValue
from flydsl.expr.typing import T

_CANDIDATE_DIR = str(Path(__file__).resolve().parent)
if _CANDIDATE_DIR not in sys.path:
    sys.path.insert(0, _CANDIDATE_DIR)

from flydsl_v0.fused_moe_bf16 import compile_moe_stage1, compile_moe_stage2


MODEL_DIM = 7168
INTER_DIM = 2048
EXPERTS = 32
TOPK = 4
SCALE_BLOCK = 128
TILE_M = 64
TILE_N = 128
TILE_K = 128
THREADS = 256


# ANTI_HACK_MANIFEST: {"forbidden_api_used": [], "main_compute_kernels": ["route_count", "route_prefix_pad", "route_scatter", "blockscale_dequant_input", "blockscale_dequant_preshuffle_w1", "blockscale_dequant_preshuffle_w2", "flydsl_moe_gemm1_silu", "flydsl_moe_gemm2_weighted_f32", "cast_f32_to_bf16"], "single_runtime_op": true}
ANTI_HACK_MANIFEST = {
    "forbidden_api_used": [],
    "main_compute_kernels": [
        "route_count",
        "route_prefix_pad",
        "route_scatter",
        "blockscale_dequant_input",
        "blockscale_dequant_preshuffle_w1",
        "blockscale_dequant_preshuffle_w2",
        "flydsl_moe_gemm1_silu",
        "flydsl_moe_gemm2_weighted_f32",
        "cast_f32_to_bf16",
    ],
    "single_runtime_op": True,
}


def _resource(tensor: fx.Tensor):
    return buffer_ops.create_buffer_resource(tensor, max_size=True)


def _atomic_i32_add(tensor: fx.Tensor, element_idx, value: int = 1):
    """Emit an agent-scope i32 atomic add and return its previous value."""
    base = buffer_ops.extract_base_index(tensor)
    idx = arith.index_cast(T.index, element_idx)
    byte_addr = base + idx * fx.Index(4)
    ptr = buffer_ops.create_llvm_ptr(byte_addr, address_space=1)
    return llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add,
        ptr,
        arith.constant(value, type=T.i32),
        llvm.AtomicOrdering.monotonic,
        syncscope="agent",
        alignment=4,
    ).result


@flyc.kernel(name="lumen_v0_dequant_input")
def _dequant_input_kernel(
    out_bf16: fx.Tensor,
    input_q: fx.Tensor,
    input_scale: fx.Tensor,
    total_elems: fx.Int32,
):
    tid = gpu.block_id("x") * fx.Index(THREADS) + gpu.thread_id("x")
    total = arith.index_cast(T.index, total_elems)
    groups = total // fx.Index(4)
    if tid < groups:
        q_rsrc = _resource(input_q)
        scale_rsrc = _resource(input_scale)
        out_rsrc = _resource(out_bf16)
        elem = tid * fx.Index(4)
        row = elem // fx.Index(MODEL_DIM)
        col = elem % fx.Index(MODEL_DIM)
        scale_idx = row * fx.Index(MODEL_DIM // SCALE_BLOCK) + col // fx.Index(SCALE_BLOCK)
        q_bits = buffer_ops.buffer_load(q_rsrc, tid, vec_width=1, dtype=T.i32)
        q_lo = rocdl.cvt_pk_f32_fp8(T.f32x2, q_bits, False)
        q_hi = rocdl.cvt_pk_f32_fp8(T.f32x2, q_bits, True)
        scale = buffer_ops.buffer_load(scale_rsrc, scale_idx, vec_width=1, dtype=T.f32)
        out_vals = []
        for i in range_constexpr(4):
            q_pair = q_lo if i < 2 else q_hi
            q_f32 = vector.extract(q_pair, static_position=[i % 2], dynamic_position=[])
            value = ArithValue(q_f32) * ArithValue(scale)
            out_vals.append(ArithValue(value).truncf(T.f16))
        out_vec = vector.from_elements(T.f16x4, out_vals)
        buffer_ops.buffer_store(out_vec, out_rsrc, elem)


@flyc.jit
def _launch_dequant_input(
    out_bf16: fx.Tensor,
    input_q: fx.Tensor,
    input_scale: fx.Tensor,
    total_elems: fx.Int32,
    stream: fx.Stream,
):
    total = arith.index_cast(T.index, total_elems) // fx.Index(4)
    grid = (total + fx.Index(THREADS - 1)) // fx.Index(THREADS)
    _dequant_input_kernel(out_bf16, input_q, input_scale, total_elems).launch(
        grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


@functools.lru_cache(maxsize=4)
def _make_dequant_shuffle_launcher(rows: int, cols: int, tag: str):
    """Build a direct FP8/blockscale -> preshuffled BF16 weight transform."""
    total = EXPERTS * rows * cols
    total_groups = total // 4
    col_tiles = cols // 32
    scale_cols = cols // SCALE_BLOCK
    scale_rows = rows // SCALE_BLOCK
    module_name = f"lumen_v0_dequant_shuffle_{tag}_{rows}x{cols}"

    @flyc.kernel(name=module_name)
    def dequant_shuffle_kernel(
        out_bf16: fx.Tensor,
        weight_q: fx.Tensor,
        weight_scale: fx.Tensor,
    ):
        tid = gpu.block_id("x") * fx.Index(THREADS) + gpu.thread_id("x")
        if tid < fx.Index(total_groups):
            q_rsrc = _resource(weight_q)
            scale_rsrc = _resource(weight_scale)
            out_rsrc = _resource(out_bf16)

            expert_stride = fx.Index(rows * cols)
            elem = tid * fx.Index(4)
            expert = elem // expert_stride
            rem = elem % expert_stride
            row = rem // fx.Index(cols)
            col = rem % fx.Index(cols)

            scale_idx = (
                expert * fx.Index(scale_rows * scale_cols)
                + (row // fx.Index(SCALE_BLOCK)) * fx.Index(scale_cols)
                + col // fx.Index(SCALE_BLOCK)
            )
            q_bits = buffer_ops.buffer_load(q_rsrc, tid, vec_width=1, dtype=T.i32)
            q_lo = rocdl.cvt_pk_f32_fp8(T.f32x2, q_bits, False)
            q_hi = rocdl.cvt_pk_f32_fp8(T.f32x2, q_bits, True)
            scale = buffer_ops.buffer_load(scale_rsrc, scale_idx, vec_width=1, dtype=T.f32)
            out_vals = []
            for i in range_constexpr(4):
                q_pair = q_lo if i < 2 else q_hi
                q_f32 = vector.extract(q_pair, static_position=[i % 2], dynamic_position=[])
                value = ArithValue(q_f32) * ArithValue(scale)
                out_vals.append(ArithValue(value).truncf(T.f16))
            value_bf16x4 = vector.from_elements(T.f16x4, out_vals)

            # shuffle_weight(layout=(16,16)) for a two-byte element:
            # [N/16,16,K/32,4,8] -> [N/16,K/32,4,16,8].
            n0 = row // fx.Index(16)
            n_lane = row % fx.Index(16)
            k0 = col // fx.Index(32)
            k_rem = col % fx.Index(32)
            k_group = k_rem // fx.Index(8)
            k_elem = k_rem % fx.Index(8)
            dst_local = (
                ((((n0 * fx.Index(col_tiles) + k0) * fx.Index(4) + k_group) * fx.Index(16) + n_lane)
                 * fx.Index(8))
                + k_elem
            )
            dst = expert * expert_stride + dst_local
            buffer_ops.buffer_store(value_bf16x4, out_rsrc, dst)

    @flyc.jit
    def launch(
        out_bf16: fx.Tensor,
        weight_q: fx.Tensor,
        weight_scale: fx.Tensor,
        stream: fx.Stream,
    ):
        grid = (fx.Index(total_groups) + fx.Index(THREADS - 1)) // fx.Index(THREADS)
        dequant_shuffle_kernel(out_bf16, weight_q, weight_scale).launch(
            grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch


@flyc.kernel(name="lumen_v0_route_clear")
def _route_clear_kernel(counts: fx.Tensor, scatter_counts: fx.Tensor):
    tid = gpu.thread_id("x")
    if tid < fx.Index(EXPERTS):
        counts_rsrc = _resource(counts)
        scatter_rsrc = _resource(scatter_counts)
        zero = arith.constant(0, type=T.i32)
        buffer_ops.buffer_store(zero, counts_rsrc, tid)
        buffer_ops.buffer_store(zero, scatter_rsrc, tid)


@flyc.jit
def _launch_route_clear(counts: fx.Tensor, scatter_counts: fx.Tensor, stream: fx.Stream):
    _route_clear_kernel(counts, scatter_counts).launch(
        grid=(1, 1, 1), block=(64, 1, 1), stream=stream
    )


@flyc.kernel(name="lumen_v0_route_count")
def _route_count_kernel(topk_ids: fx.Tensor, counts: fx.Tensor, routes: fx.Int32):
    tid = gpu.block_id("x") * fx.Index(THREADS) + gpu.thread_id("x")
    route_count = arith.index_cast(T.index, routes)
    if tid < route_count:
        ids_rsrc = _resource(topk_ids)
        expert = buffer_ops.buffer_load(ids_rsrc, tid, vec_width=1, dtype=T.i32)
        _atomic_i32_add(counts, expert)


@flyc.jit
def _launch_route_count(
    topk_ids: fx.Tensor,
    counts: fx.Tensor,
    routes: fx.Int32,
    stream: fx.Stream,
):
    count = arith.index_cast(T.index, routes)
    grid = (count + fx.Index(THREADS - 1)) // fx.Index(THREADS)
    _route_count_kernel(topk_ids, counts, routes).launch(
        grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


@flyc.kernel(name="lumen_v0_route_prefix_pad")
def _route_prefix_pad_kernel(
    counts: fx.Tensor,
    offsets: fx.Tensor,
    scatter_counts: fx.Tensor,
    sorted_ids: fx.Tensor,
    sorted_weights: fx.Tensor,
    expert_ids: fx.Tensor,
    padded_count_out: fx.Tensor,
    tokens: fx.Int32,
):
    if gpu.thread_id("x") == fx.Index(0):
        counts_rsrc = _resource(counts)
        offsets_rsrc = _resource(offsets)
        scatter_rsrc = _resource(scatter_counts)
        sorted_ids_rsrc = _resource(sorted_ids)
        sorted_weights_rsrc = _resource(sorted_weights)
        expert_ids_rsrc = _resource(expert_ids)
        padded_rsrc = _resource(padded_count_out)

        running = fx.Int32(0)
        zero_i32 = fx.Int32(0)
        zero_f32 = fx.Float32(0.0)

        for expert in range_constexpr(EXPERTS):
            count_raw = buffer_ops.buffer_load(counts_rsrc, fx.Index(expert), vec_width=1, dtype=T.i32)
            count = fx.Int32(count_raw)
            padded = ((count + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)) * fx.Int32(TILE_M)
            buffer_ops.buffer_store(running, offsets_rsrc, fx.Index(expert))
            buffer_ops.buffer_store(zero_i32, scatter_rsrc, fx.Index(expert))

            block_start = running // fx.Int32(TILE_M)
            blocks = padded // fx.Int32(TILE_M)
            for j in range(fx.Index(0), ArithValue(blocks).index_cast(T.index), fx.Index(1)):
                block_idx = block_start + arith.index_cast(T.i32, j)
                buffer_ops.buffer_store(fx.Int32(expert), expert_ids_rsrc, block_idx)

            padding = padded - count
            for j in range(fx.Index(0), ArithValue(padding).index_cast(T.index), fx.Index(1)):
                dst = running + count + arith.index_cast(T.i32, j)
                buffer_ops.buffer_store(zero_i32, sorted_ids_rsrc, dst)
                buffer_ops.buffer_store(zero_f32, sorted_weights_rsrc, dst)
            running = running + padded

        buffer_ops.buffer_store(running // fx.Int32(TILE_M), padded_rsrc, fx.Index(0))


@flyc.jit
def _launch_route_prefix_pad(
    counts: fx.Tensor,
    offsets: fx.Tensor,
    scatter_counts: fx.Tensor,
    sorted_ids: fx.Tensor,
    sorted_weights: fx.Tensor,
    expert_ids: fx.Tensor,
    padded_count_out: fx.Tensor,
    tokens: fx.Int32,
    stream: fx.Stream,
):
    _route_prefix_pad_kernel(
        counts,
        offsets,
        scatter_counts,
        sorted_ids,
        sorted_weights,
        expert_ids,
        padded_count_out,
        tokens,
    ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


@flyc.kernel(name="lumen_v0_route_scatter")
def _route_scatter_kernel(
    topk_ids: fx.Tensor,
    topk_weights: fx.Tensor,
    offsets: fx.Tensor,
    scatter_counts: fx.Tensor,
    sorted_ids: fx.Tensor,
    sorted_weights: fx.Tensor,
    routes: fx.Int32,
):
    tid = gpu.block_id("x") * fx.Index(THREADS) + gpu.thread_id("x")
    route_count = arith.index_cast(T.index, routes)
    if tid < route_count:
        ids_rsrc = _resource(topk_ids)
        weights_rsrc = _resource(topk_weights)
        offsets_rsrc = _resource(offsets)
        sorted_ids_rsrc = _resource(sorted_ids)
        sorted_weights_rsrc = _resource(sorted_weights)

        expert_raw = buffer_ops.buffer_load(ids_rsrc, tid, vec_width=1, dtype=T.i32)
        expert = fx.Int32(expert_raw)
        rank_raw = _atomic_i32_add(scatter_counts, expert)
        rank = fx.Int32(rank_raw)
        offset_raw = buffer_ops.buffer_load(offsets_rsrc, expert, vec_width=1, dtype=T.i32)
        dst = fx.Int32(offset_raw) + rank

        route_i32 = arith.index_cast(T.i32, tid)
        token = route_i32 // fx.Int32(TOPK)
        weight = buffer_ops.buffer_load(weights_rsrc, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(token, sorted_ids_rsrc, dst)
        buffer_ops.buffer_store(weight, sorted_weights_rsrc, dst)


@flyc.jit
def _launch_route_scatter(
    topk_ids: fx.Tensor,
    topk_weights: fx.Tensor,
    offsets: fx.Tensor,
    scatter_counts: fx.Tensor,
    sorted_ids: fx.Tensor,
    sorted_weights: fx.Tensor,
    routes: fx.Int32,
    stream: fx.Stream,
):
    count = arith.index_cast(T.index, routes)
    grid = (count + fx.Index(THREADS - 1)) // fx.Index(THREADS)
    _route_scatter_kernel(
        topk_ids,
        topk_weights,
        offsets,
        scatter_counts,
        sorted_ids,
        sorted_weights,
        routes,
    ).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)


@flyc.kernel(name="lumen_v0_zero_f32")
def _zero_f32_kernel(out: fx.Tensor, total_elems: fx.Int32):
    tid = gpu.block_id("x") * fx.Index(THREADS) + gpu.thread_id("x")
    total = arith.index_cast(T.index, total_elems)
    if tid < total:
        out_rsrc = _resource(out)
        buffer_ops.buffer_store(fx.Float32(0.0), out_rsrc, tid)


@flyc.jit
def _launch_zero_f32(out: fx.Tensor, total_elems: fx.Int32, stream: fx.Stream):
    total = arith.index_cast(T.index, total_elems)
    grid = (total + fx.Index(THREADS - 1)) // fx.Index(THREADS)
    _zero_f32_kernel(out, total_elems).launch(
        grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


@flyc.kernel(name="lumen_v0_cast_f32_bf16")
def _cast_f32_bf16_kernel(out: fx.Tensor, inp: fx.Tensor, total_elems: fx.Int32):
    tid = gpu.block_id("x") * fx.Index(THREADS) + gpu.thread_id("x")
    total = arith.index_cast(T.index, total_elems)
    if tid < total:
        inp_rsrc = _resource(inp)
        out_rsrc = _resource(out)
        value = buffer_ops.buffer_load(inp_rsrc, tid, vec_width=1, dtype=T.f32)
        value_bf16 = ArithValue(value).truncf(T.bf16)
        buffer_ops.buffer_store(value_bf16, out_rsrc, tid)


@flyc.jit
def _launch_cast_f32_bf16(
    out: fx.Tensor,
    inp: fx.Tensor,
    total_elems: fx.Int32,
    stream: fx.Stream,
):
    total = arith.index_cast(T.index, total_elems)
    grid = (total + fx.Index(THREADS - 1)) // fx.Index(THREADS)
    _cast_f32_bf16_kernel(out, inp, total_elems).launch(
        grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


class _RuntimeState:
    def __init__(self, **values) -> None:
        for name, value in values.items():
            setattr(self, name, value)


def _allocate_state(tokens: int, device: torch.device) -> _RuntimeState:
    routes = tokens * TOPK
    max_blocks = (routes + EXPERTS * (TILE_M - 1) + TILE_M - 1) // TILE_M
    sorted_capacity = max_blocks * TILE_M
    return _RuntimeState(
        tokens=tokens,
        max_blocks=max_blocks,
        x_f16=torch.empty(tokens * MODEL_DIM, dtype=torch.float16, device=device),
        w1_f16=torch.empty(EXPERTS * 2 * INTER_DIM * MODEL_DIM, dtype=torch.float16, device=device),
        w2_f16=torch.empty(EXPERTS * MODEL_DIM * INTER_DIM, dtype=torch.float16, device=device),
        stage1_f16=torch.empty(sorted_capacity * INTER_DIM, dtype=torch.float16, device=device),
        out_f32=torch.empty(tokens * MODEL_DIM, dtype=torch.float32, device=device),
        out_bf16=torch.empty(tokens * MODEL_DIM, dtype=torch.bfloat16, device=device),
        counts=torch.empty(EXPERTS, dtype=torch.int32, device=device),
        offsets=torch.empty(EXPERTS, dtype=torch.int32, device=device),
        scatter_counts=torch.empty(EXPERTS, dtype=torch.int32, device=device),
        sorted_ids=torch.empty(sorted_capacity, dtype=torch.int32, device=device),
        sorted_weights=torch.empty(sorted_capacity, dtype=torch.float32, device=device),
        expert_ids=torch.empty(max_blocks, dtype=torch.int32, device=device),
        padded_count=torch.empty(1, dtype=torch.int32, device=device),
        compiled={},
    )


def _compile_state(
    state: _RuntimeState,
    stage1_compiled,
    input_q: torch.Tensor,
    w1_q: torch.Tensor,
    w2_q: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    input_scale: torch.Tensor,
    fc1_scale: torch.Tensor,
    fc2_scale: torch.Tensor,
    stream,
) -> None:
    tokens = state.tokens
    routes = tokens * TOPK
    out_elems = tokens * MODEL_DIM

    w1_launcher = _make_dequant_shuffle_launcher(2 * INTER_DIM, MODEL_DIM, "w1")
    w2_launcher = _make_dequant_shuffle_launcher(MODEL_DIM, INTER_DIM, "w2")

    state.compiled["dequant_x"] = flyc.compile(
        _launch_dequant_input,
        state.x_f16,
        input_q.view(-1),
        input_scale.view(-1),
        out_elems,
        stream,
    )
    state.compiled["dequant_w1"] = flyc.compile(
        w1_launcher, state.w1_f16, w1_q.view(-1), fc1_scale.view(-1), stream
    )
    state.compiled["dequant_w2"] = flyc.compile(
        w2_launcher, state.w2_f16, w2_q.view(-1), fc2_scale.view(-1), stream
    )
    state.compiled["route_clear"] = flyc.compile(
        _launch_route_clear, state.counts, state.scatter_counts, stream
    )
    state.compiled["route_count"] = flyc.compile(
        _launch_route_count, topk_ids.view(-1), state.counts, routes, stream
    )
    state.compiled["route_prefix"] = flyc.compile(
        _launch_route_prefix_pad,
        state.counts,
        state.offsets,
        state.scatter_counts,
        state.sorted_ids,
        state.sorted_weights,
        state.expert_ids,
        state.padded_count,
        tokens,
        stream,
    )
    state.compiled["route_scatter"] = flyc.compile(
        _launch_route_scatter,
        topk_ids.view(-1),
        topk_weights.view(-1),
        state.offsets,
        state.scatter_counts,
        state.sorted_ids,
        state.sorted_weights,
        routes,
        stream,
    )
    state.compiled["zero"] = flyc.compile(
        _launch_zero_f32, state.out_f32, out_elems, stream
    )
    state.compiled["cast"] = flyc.compile(
        _launch_cast_f32_bf16, state.out_bf16, state.out_f32, out_elems, stream
    )
    state.compiled["stage1"] = stage1_compiled

    stage2_launcher = compile_moe_stage2(
        inter_dim=INTER_DIM,
        hidden_size=MODEL_DIM,
        num_experts=EXPERTS,
        tile_m=TILE_M,
        tile_n=TILE_N,
        tile_k=TILE_K,
    )
    state.compiled["stage2"] = flyc.compile(
        stage2_launcher,
        state.out_f32,
        state.stage1_f16,
        state.w2_f16,
        state.expert_ids,
        state.sorted_ids,
        state.sorted_weights,
        state.padded_count,
        state.max_blocks,
        stream,
    )


class Model(nn.Module):
    """Lumen Table2 MoE implemented exclusively by custom FlyDSL kernels."""

    def __init__(self) -> None:
        super().__init__()
        self._states: dict[tuple[str, int | None, int], _RuntimeState] = {}

        # Atrex gives candidate construction and the first forward independent
        # wall-clock budgets.  Compile the largest MLIR module here so the
        # first data-dependent call only has to lower the light plumbing plus
        # stage 2.  FlyDSL's one-dimensional tensor ABI is size-dynamic, so the
        # compiled function accepts every token bucket's real buffers.
        device = torch.device("cuda", torch.cuda.current_device())
        stream = torch.cuda.current_stream(device=device)
        dummy_f16 = torch.empty(1, dtype=torch.float16, device=device)
        dummy_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        stage1_launcher = compile_moe_stage1(
            inter_dim=INTER_DIM,
            hidden_size=MODEL_DIM,
            num_experts=EXPERTS,
            tile_m=TILE_M,
            tile_n=TILE_N,
            tile_k=TILE_K,
        )
        self._stage1_compiled = flyc.compile(
            stage1_launcher,
            dummy_f16,
            dummy_f16,
            dummy_f16,
            dummy_i32,
            dummy_i32,
            dummy_i32,
            1,
            stream,
        )

    def forward(
        self,
        input_q: torch.Tensor,
        w1_q: torch.Tensor,
        w2_q: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        input_scale: torch.Tensor,
        fc1_scale: torch.Tensor,
        fc2_scale: torch.Tensor,
    ) -> torch.Tensor:
        tokens = int(input_q.shape[0])
        if tokens not in (1024, 2048, 4096, 8192, 16384):
            raise ValueError(f"unsupported Lumen token bucket: {tokens}")
        if int(input_q.shape[1]) != MODEL_DIM:
            raise ValueError("model dimension mismatch")

        device = input_q.device
        key = (device.type, device.index, tokens)
        state = self._states.get(key)
        if state is None:
            state = _allocate_state(tokens, device)
            self._states[key] = state

        stream = torch.cuda.current_stream(device=device)
        if not state.compiled:
            _compile_state(
                state,
                self._stage1_compiled,
                input_q,
                w1_q,
                w2_q,
                topk_weights,
                topk_ids,
                input_scale,
                fc1_scale,
                fc2_scale,
                stream,
            )

        compiled = state.compiled
        routes = tokens * TOPK
        out_elems = tokens * MODEL_DIM

        compiled["dequant_x"](
            state.x_f16,
            input_q.view(-1),
            input_scale.view(-1),
            out_elems,
            stream,
        )
        compiled["dequant_w1"](
            state.w1_f16, w1_q.view(-1), fc1_scale.view(-1), stream
        )
        compiled["dequant_w2"](
            state.w2_f16, w2_q.view(-1), fc2_scale.view(-1), stream
        )

        compiled["route_clear"](state.counts, state.scatter_counts, stream)
        compiled["route_count"](topk_ids.view(-1), state.counts, routes, stream)
        compiled["route_prefix"](
            state.counts,
            state.offsets,
            state.scatter_counts,
            state.sorted_ids,
            state.sorted_weights,
            state.expert_ids,
            state.padded_count,
            tokens,
            stream,
        )
        compiled["route_scatter"](
            topk_ids.view(-1),
            topk_weights.view(-1),
            state.offsets,
            state.scatter_counts,
            state.sorted_ids,
            state.sorted_weights,
            routes,
            stream,
        )

        compiled["stage1"](
            state.stage1_f16,
            state.x_f16,
            state.w1_f16,
            state.expert_ids,
            state.sorted_ids,
            state.padded_count,
            state.max_blocks,
            stream,
        )
        compiled["zero"](state.out_f32, out_elems, stream)
        compiled["stage2"](
            state.out_f32,
            state.stage1_f16,
            state.w2_f16,
            state.expert_ids,
            state.sorted_ids,
            state.sorted_weights,
            state.padded_count,
            state.max_blocks,
            stream,
        )
        compiled["cast"](state.out_bf16, state.out_f32, out_elems, stream)
        return state.out_bf16.view(tokens, MODEL_DIM)
