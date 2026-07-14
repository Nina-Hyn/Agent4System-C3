"""Three-layer performance model for C3 scheduling and C3.5 inference.

Layers
------
1. **AEC contract** (:class:`~c3.hardware.HardwareSpec`) — C3.2/C3.3 kernel
   tuning limits (threads/block, smem, precision set, Winograd/im2col flags).
2. **C2 DMA cycle model** (:class:`DmaCycleModel`) — host↔device transfer
   cost in the style of the C2 grader (32 B/cycle payload, chunk switches).
3. **Runtime GPU** (:class:`RuntimeGpuSpec`) — values **probed from CuPy**
   on the machine that actually runs C3.5 (no hard-coded H200 constants).

The competition spec only states “GPU + NVML + CuPy”; it does **not** name a
card model.  Roofline numbers are therefore relative guides for picking
strategies (workspace reuse, batch sizing), not absolute time predictions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .hardware import DEFAULT_HARDWARE, HardwareSpec
from .ir import Graph
from .shape_infer import infer_shapes_and_dtypes

try:
    import cupy as cp
except Exception:  # pragma: no cover - import without CUDA
    cp = None  # type: ignore


# ---------------------------------------------------------------------------
# Layer 2 — C2 virtual-device DMA model (Track-C/C2 grader)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DmaCycleModel:
    """C2 grader DMA virtual-cycle parameters."""

    setup_zero_copy: int = 45
    setup_default: int = 100
    bytes_per_cycle: int = 32
    chunk_switch_cycles: int = 24
    alignment_penalty: int = 13
    alignment_bytes: int = 64
    device_clock_ghz: float = 1.5


DEFAULT_DMA = DmaCycleModel()


def dma_cycles(
    nbytes: int,
    *,
    registered: bool = True,
    alignment: int = 256,
    chunk_bytes: int = 65536,
    queue_depth: int = 2,
    concurrency: int = 2,
    dma: DmaCycleModel = DEFAULT_DMA,
) -> int:
    """Return C2-style DMA cycle count for *nbytes* transfer."""
    setup = dma.setup_zero_copy if registered else dma.setup_default
    parallelism = max(1, min(queue_depth, concurrency, 2))
    payload = math.ceil(max(0, int(nbytes)) / dma.bytes_per_cycle)
    chunks = max(1, math.ceil(max(0, int(nbytes)) / chunk_bytes))
    penalty = dma.alignment_penalty if alignment < dma.alignment_bytes else 0
    return int(
        setup
        + math.ceil(payload / parallelism)
        + dma.chunk_switch_cycles * (chunks - 1)
        + penalty
    )


def dma_time_s(nbytes: int, dma: DmaCycleModel = DEFAULT_DMA, **kwargs) -> float:
    return dma_cycles(nbytes, dma=dma, **kwargs) / (dma.device_clock_ghz * 1e9)


# ---------------------------------------------------------------------------
# Layer 3 — runtime NVIDIA GPU (CuPy probe, C3.5 execution)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RuntimeGpuSpec:
    """Physical GPU properties probed at runtime (C3.5 CuPy path)."""

    name: str
    total_mem_bytes: int
    fp32_tflops: float
    mem_bandwidth_gbps: float
    h2d_pcie_gbps: float = 32.0
    probed: bool = True

    @classmethod
    def fallback(cls) -> "RuntimeGpuSpec":
        """Conservative defaults when CUDA properties are unavailable."""
        return cls(
            name="generic-cuda-gpu",
            total_mem_bytes=8 * 1024 * 1024 * 1024,
            fp32_tflops=20.0,
            mem_bandwidth_gbps=900.0,
            probed=False,
        )


def detect_runtime_gpu(device_id: int = 0) -> RuntimeGpuSpec:
    """Probe device attributes via CuPy; never assumes a particular SKU."""
    if cp is None:
        return RuntimeGpuSpec.fallback()
    try:
        props = cp.cuda.runtime.getDeviceProperties(device_id)
        name = props["name"]
        if isinstance(name, bytes):
            name = name.decode()
        total_mem = int(props["totalGlobalMem"])
        mem_clock_khz = int(props.get("memoryClockRate", 0) or 0)
        bus_width = int(props.get("memoryBusWidth", 0) or 0)
        if mem_clock_khz > 0 and bus_width > 0:
            bw_gbps = 2.0 * mem_clock_khz * 1e3 * (bus_width / 8.0) / 1e9
        else:
            # Unknown bus — scale with memory size as a weak heuristic.
            bw_gbps = max(200.0, min(4800.0, total_mem / (512 * 1024 * 1024) * 100.0))

        sm_count = int(props["multiProcessorCount"])
        clock_ghz = float(props.get("clockRate", 1_500_000)) / 1e6
        # ~64 FP32 FLOPs/cycle/SM is a conservative datacenter-GPU estimate.
        fp32_from_sm = sm_count * 64.0 * 2.0 * clock_ghz / 1000.0
        # MIG / restricted profiles may report very few SMs — use bandwidth ridge.
        fp32_from_bw = bw_gbps * 0.12
        fp32_tflops = max(5.0, fp32_from_sm, fp32_from_bw * 0.25)
        if sm_count < 16:
            fp32_tflops = max(fp32_tflops, fp32_from_bw)
        return RuntimeGpuSpec(
            name=str(name),
            total_mem_bytes=total_mem,
            fp32_tflops=fp32_tflops,
            mem_bandwidth_gbps=bw_gbps,
        )
    except Exception:
        return RuntimeGpuSpec.fallback()


# ---------------------------------------------------------------------------
# Roofline + operator cost
# ---------------------------------------------------------------------------

def arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    if bytes_moved <= 0:
        return float("inf")
    return flops / bytes_moved


def roofline_time_s(
    flops: float,
    bytes_moved: float,
    gpu: RuntimeGpuSpec,
) -> Tuple[float, str]:
    """Return (seconds, bottleneck) with bottleneck in {'compute', 'memory'}."""
    compute_s = flops / (gpu.fp32_tflops * 1e12) if flops > 0 else 0.0
    memory_s = bytes_moved / (gpu.mem_bandwidth_gbps * 1e9) if bytes_moved > 0 else 0.0
    if compute_s >= memory_s:
        return compute_s, "compute"
    return memory_s, "memory"


def im2col_conv_cost(
    batch: int,
    cin: int,
    cout: int,
    h: int,
    w: int,
    kh: int,
    kw: int,
    out_h: int,
    out_w: int,
) -> Tuple[float, float, int]:
    """FLOPs, bytes moved, im2col workspace bytes for im2col+GEMM conv."""
    cols_elems = batch * out_h * out_w * cin * kh * kw
    flops = 2.0 * cols_elems * cout
    input_bytes = batch * cin * h * w * 4
    weight_bytes = cout * cin * kh * kw * 4
    output_bytes = batch * cout * out_h * out_w * 4
    cols_bytes = cols_elems * 4
    bytes_moved = input_bytes + weight_bytes + output_bytes + 2 * cols_bytes
    return flops, bytes_moved, cols_bytes


def h2d_time_s(
    nbytes: int,
    *,
    gpu: RuntimeGpuSpec,
    dma: DmaCycleModel = DEFAULT_DMA,
    **dma_kwargs,
) -> float:
    """Wall-time estimate: max(PCIe bytes/s, C2 DMA virtual cycles)."""
    pcie_s = nbytes / (gpu.h2d_pcie_gbps * 1e9) if nbytes > 0 else 0.0
    return max(pcie_s, dma_time_s(nbytes, dma=dma, **dma_kwargs))


@dataclass(frozen=True)
class ConvLayerCost:
    node_name: str
    batch: int
    cin: int
    cout: int
    h: int
    w: int
    kh: int
    kw: int
    flops: float
    bytes_moved: float
    workspace_bytes: int
    arithmetic_intensity: float
    bottleneck: str
    strategy: str  # 'im2col' | 'winograd' (planning only for C3.2)


@dataclass
class InferencePlan:
    """Actionable C3.5 execution plan derived from the performance model."""

    batch_size: int
    effective_batch_size: int
    conv_workspace_bytes: int
    max_compute_streams: int
    prefetch_distance: int
    slot_materialization_limit_bytes: int
    device_arena_size_bytes: int
    trim_mempool_after_batch: bool
    stream_weights: bool
    total_weight_bytes: int
    resident_weight_bytes: int
    estimated_peak_device_bytes: int
    estimated_compute_s: float
    estimated_memory_s: float
    estimated_h2d_s: float
    estimated_launch_s: float
    dominant_bottleneck: str
    gpu: RuntimeGpuSpec
    aec: HardwareSpec
    conv_layers: List[ConvLayerCost] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, object]:
        return {
            "gpu_name": self.gpu.name,
            "gpu_probed": self.gpu.probed,
            "gpu_mem_gib": round(self.gpu.total_mem_bytes / (1024 ** 3), 2),
            "fp32_tflops_est": round(self.gpu.fp32_tflops, 1),
            "mem_bandwidth_gbps_est": round(self.gpu.mem_bandwidth_gbps, 1),
            "batch_size": self.batch_size,
            "effective_batch_size": self.effective_batch_size,
            "conv_workspace_mib": round(self.conv_workspace_bytes / (1024 ** 2), 2),
            "max_compute_streams": self.max_compute_streams,
            "slot_materialization_limit_mib": round(
                self.slot_materialization_limit_bytes / (1024 ** 2), 2
            ),
            "device_arena_size_mib": round(
                self.device_arena_size_bytes / (1024 ** 2), 2
            ),
            "trim_mempool_after_batch": self.trim_mempool_after_batch,
            "stream_weights": self.stream_weights,
            "total_weight_mib": round(self.total_weight_bytes / (1024 ** 2), 2),
            "resident_weight_mib": round(self.resident_weight_bytes / (1024 ** 2), 2),
            "estimated_peak_device_mib": round(
                self.estimated_peak_device_bytes / (1024 ** 2), 2
            ),
            "estimated_compute_ms": round(self.estimated_compute_s * 1e3, 4),
            "estimated_memory_ms": round(self.estimated_memory_s * 1e3, 4),
            "estimated_h2d_ms": round(self.estimated_h2d_s * 1e3, 4),
            "estimated_launch_ms": round(self.estimated_launch_s * 1e3, 4),
            "dominant_bottleneck": self.dominant_bottleneck,
            "dominant_conv_bottleneck": (
                self.conv_layers[0].bottleneck if self.conv_layers else None
            ),
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Unified model
# ---------------------------------------------------------------------------

class PerformanceModel:
    """Facade combining AEC contract, DMA model, and runtime GPU probe."""

    def __init__(
        self,
        aec: HardwareSpec = DEFAULT_HARDWARE,
        dma: DmaCycleModel = DEFAULT_DMA,
        gpu: Optional[RuntimeGpuSpec] = None,
        device_id: int = 0,
    ):
        self.aec = aec
        self.dma = dma
        self.gpu = gpu if gpu is not None else detect_runtime_gpu(device_id)

    def select_conv_strategy(
        self,
        kh: int,
        kw: int,
        stride_h: int,
        stride_w: int,
        dilation_h: int = 1,
        dilation_w: int = 1,
    ) -> str:
        """Return planning label for C3.2 decomposition (execution uses im2col)."""
        if (
            self.aec.supports_winograd
            and kh == 3
            and kw == 3
            and stride_h == 1
            and stride_w == 1
            and dilation_h == 1
            and dilation_w == 1
        ):
            return "winograd"
        if self.aec.supports_im2col:
            return "im2col"
        return "direct"

    def analyze_conv_layer(
        self,
        node_name: str,
        batch: int,
        cin: int,
        cout: int,
        h: int,
        w: int,
        kh: int,
        kw: int,
        sh: int = 1,
        sw: int = 1,
        dh: int = 1,
        dw: int = 1,
    ) -> ConvLayerCost:
        hp = h + 0  # caller supplies padded spatial size when known
        wp = w
        out_h = (hp - (dh * (kh - 1) + 1)) // sh + 1
        out_w = (wp - (dw * (kw - 1) + 1)) // sw + 1
        flops, moved, ws = im2col_conv_cost(batch, cin, cout, h, w, kh, kw, out_h, out_w)
        ai = arithmetic_intensity(flops, moved)
        _, bottleneck = roofline_time_s(flops, moved, self.gpu)
        strategy = self.select_conv_strategy(kh, kw, sh, sw, dh, dw)
        return ConvLayerCost(
            node_name=node_name,
            batch=batch,
            cin=cin,
            cout=cout,
            h=h,
            w=w,
            kh=kh,
            kw=kw,
            flops=flops,
            bytes_moved=moved,
            workspace_bytes=ws,
            arithmetic_intensity=ai,
            bottleneck=bottleneck,
            strategy=strategy,
        )

    def recommend_conv_workspace_bytes(
        self,
        graph: Graph,
        batch: int,
    ) -> int:
        peak = 0
        for layer in self.analyze_graph_convs(graph, batch):
            peak = max(peak, layer.workspace_bytes)
        return peak

    def analyze_graph_convs(self, graph: Graph, batch: int) -> List[ConvLayerCost]:
        shapes, _ = infer_shapes_and_dtypes(graph, default_batch=batch)
        layers: List[ConvLayerCost] = []
        for node in graph.nodes:
            conv_nodes = []
            if node.op_type == "Conv":
                conv_nodes.append(node)
            elif node.op_type == "FusedConv2dBatchNorm":
                conv_nodes.extend(
                    sub for sub in node.attr("_fused_nodes", [])
                    if sub.op_type == "Conv"
                )
            for conv in conv_nodes:
                weight = graph.initializers.get(conv.inputs[1])
                if weight is None:
                    continue
                x_shape = shapes.get(conv.inputs[0])
                if not x_shape or len(x_shape) != 4:
                    continue
                _, cin, h, w = x_shape
                pads = conv.attr("pads") or [0, 0, 0, 0]
                pt, pl, pb, pr = [int(value) for value in pads]
                h += pt + pb
                w += pl + pr
                cout, _, kh, kw = (int(v) for v in weight.shape)
                sh, sw = _pair(conv.attr("strides"), 1)
                dh, dw = _pair(conv.attr("dilations"), 1)
                layers.append(
                    self.analyze_conv_layer(
                        conv.name, batch, cin, cout, h, w, kh, kw, sh, sw, dh, dw
                    )
                )
        layers.sort(key=lambda item: item.workspace_bytes, reverse=True)
        return layers

    def recommend_batch_size(
        self,
        requested: int,
        workspace_bytes: int,
        *,
        mem_fraction: float = 0.35,
    ) -> int:
        """Shrink batch if im2col workspace alone would exceed *mem_fraction* of VRAM."""
        if workspace_bytes <= 0:
            return max(1, requested)
        budget = int(self.gpu.total_mem_bytes * mem_fraction)
        if workspace_bytes <= budget:
            return max(1, requested)
        scaled = max(1, int(requested * budget / workspace_bytes))
        return min(requested, scaled)

    def estimate_device_peak_bytes(
        self,
        graph: Graph,
        batch: int,
        workspace_bytes: int,
        resident_weight_bytes: Optional[int] = None,
    ) -> int:
        """Estimate CuPy peak reservation, including composed-op temporaries.

        CuPy expressions allocate an operator result before the lifetime slot is
        materialised.  Large convolutions additionally create a GEMM output and
        an NCHW contiguous copy.  The allocator can retain split blocks until
        every sibling is released, so a fragmentation factor is part of the
        model instead of treating the im2col workspace as the whole peak.
        """
        shapes, dtypes = infer_shapes_and_dtypes(graph, default_batch=batch)
        activation_peak = 0
        input_bytes = 0
        for name, shape in shapes.items():
            if name in graph.initializers:
                continue
            dtype = np.dtype(dtypes.get(name, np.float32))
            nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            activation_peak = max(activation_peak, nbytes)
            if name in graph.input_names:
                input_bytes += nbytes

        weight_bytes = (
            sum(int(value.nbytes) for value in graph.initializers.values())
            if resident_weight_bytes is None
            else int(resident_weight_bytes)
        )
        # result + contiguous layout + bias/epilogue + optional lifetime slot
        composed_temporaries = 4 * activation_peak
        live_bytes = weight_bytes + input_bytes + workspace_bytes + composed_temporaries
        allocator_fragmentation = 1.60
        cuda_context_allowance = 96 * 1024 * 1024
        return int(live_bytes * allocator_fragmentation) + cuda_context_allowance

    def _roofline_summary(
        self,
        graph: Graph,
        batch: int,
        conv_layers: List[ConvLayerCost],
    ) -> Tuple[float, float, float, float, str]:
        shapes, dtypes = infer_shapes_and_dtypes(graph, default_batch=batch)

        def nbytes(name: str) -> int:
            shape = shapes.get(name)
            if shape is None:
                return int(graph.initializers[name].nbytes) if name in graph.initializers else 0
            dtype = np.dtype(dtypes.get(name, np.float32))
            return int(np.prod(shape, dtype=np.int64)) * dtype.itemsize

        conv_flops = sum(layer.flops for layer in conv_layers)
        conv_bytes = sum(layer.bytes_moved for layer in conv_layers)
        compute_s = conv_flops / (self.gpu.fp32_tflops * 1e12) if conv_flops else 0.0

        # im2col is a gather/scatter workload.  Integer address generation and
        # imperfect cache reuse keep it well below streaming peak bandwidth on
        # NVIDIA-like GPUs; 15% is a conservative portable efficiency target.
        gather_bandwidth_efficiency = 0.15
        memory_s = (
            conv_bytes
            / (self.gpu.mem_bandwidth_gbps * 1e9 * gather_bandwidth_efficiency)
            if conv_bytes else 0.0
        )

        other_flops = 0.0
        other_bytes = 0
        gemm_compute_s = 0.0
        physical_launches = 0
        for node in graph.nodes:
            if node.op_type in {"Conv", "FusedConv2dBatchNorm"}:
                physical_launches += 3
                continue

            output_elements = sum(
                nbytes(name) // max(1, np.dtype(dtypes.get(name, np.float32)).itemsize)
                for name in node.outputs if name
            )
            other_bytes += sum(nbytes(name) for name in node.inputs if name)
            other_bytes += sum(nbytes(name) for name in node.outputs if name)

            matmul_node = node
            if node.op_type == "FusedMatMulBias":
                matmul_node = next(
                    (
                        item for item in node.attr("_fused_nodes", [])
                        if item.op_type in {"MatMul", "Gemm"}
                    ),
                    node,
                )
            if matmul_node.op_type in {"MatMul", "Gemm"} or node.op_type == "FusedMatMulBias":
                weight_name = matmul_node.inputs[1] if len(matmul_node.inputs) > 1 else ""
                weight_shape = shapes.get(weight_name, ())
                if matmul_node.op_type == "Gemm" and int(matmul_node.attr("transB", 0)):
                    k_dim = int(weight_shape[-1]) if weight_shape else 1
                    n_dim = int(weight_shape[-2]) if len(weight_shape) > 1 else 1
                else:
                    k_dim = int(weight_shape[-2]) if len(weight_shape) > 1 else 1
                    n_dim = int(weight_shape[-1]) if weight_shape else 1
                flops = 2.0 * output_elements * max(1, k_dim)
                # Small KxN products under-occupy tensor/FP32 pipelines even
                # when M (tokens or samples) is large.
                utilization = max(
                    0.02,
                    min(1.0, (max(1, k_dim) * max(1, n_dim)) / (1024.0 ** 2)),
                )
                gemm_compute_s += flops / (
                    self.gpu.fp32_tflops * 1e12 * utilization
                )
                physical_launches += 2 if node.op_type == "FusedMatMulBias" else 1
                continue

            if node.op_type in {"LayerNormalization", "LayerNorm", "FusedResidualNorm"}:
                other_flops += 10.0 * output_elements
            elif node.op_type in {"Softmax", "FusedSoftmaxDropout"}:
                other_flops += 5.0 * output_elements
            elif node.op_type == "FusedEWChain":
                other_flops += max(1, len(node.attr("_fused_nodes", []))) * output_elements
            elif node.op_type in {"Add", "Mul", "Div", "Relu", "Erf"}:
                other_flops += (8.0 if node.op_type == "Erf" else 1.0) * output_elements
            physical_launches += 1

        compute_s += gemm_compute_s
        compute_s += other_flops / (self.gpu.fp32_tflops * 1e12)
        memory_s += other_bytes / (self.gpu.mem_bandwidth_gbps * 1e9)

        input_bytes = 0
        for name in graph.input_names:
            shape = shapes.get(name, ())
            dtype = np.dtype(dtypes.get(name, np.float32))
            input_bytes += int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        weight_bytes = sum(int(value.nbytes) for value in graph.initializers.values())
        transfer_s = h2d_time_s(input_bytes + weight_bytes, gpu=self.gpu, dma=self.dma)

        # Python/CuPy submission cost matters for the small MLP/Transformer
        # graphs even when the roofline compute estimate is tiny.
        launch_s = physical_launches * 4.0e-6
        components = {
            "compute": compute_s,
            "memory": memory_s,
            "h2d": transfer_s,
            "launch": launch_s,
        }
        dominant = max(components, key=components.get)
        return compute_s, memory_s, transfer_s, launch_s, dominant

    def plan_inference(
        self,
        graph: Graph,
        batch_size: Optional[int] = None,
    ) -> InferencePlan:
        batch = max(1, int(batch_size or 1))
        conv_layers = self.analyze_graph_convs(graph, batch)
        workspace = max((layer.workspace_bytes for layer in conv_layers), default=0)
        notes: List[str] = []
        weight_sizes = sorted(
            (int(value.nbytes) for value in graph.initializers.values()),
            reverse=True,
        )
        total_weight_bytes = sum(weight_sizes)
        stream_weights = total_weight_bytes > max(
            2 * 1024 ** 3,
            int(self.gpu.total_mem_bytes * 0.60),
        )
        # With distance-1 prefetch the current and next large weights may be
        # resident simultaneously.  This is the relevant peak for an external-
        # data model, not the 18+ GiB total file size.
        resident_weight_bytes = (
            sum(weight_sizes[:2]) if stream_weights else total_weight_bytes
        )
        if stream_weights:
            notes.append(
                f"stream {total_weight_bytes / (1024**3):.2f} GiB external weights; "
                f"resident window {resident_weight_bytes / (1024**2):.0f} MiB"
            )

        # C3.5 awards ten points by peak-memory rank.  Use a ranking-oriented
        # budget rather than merely avoiding OOM.  The estimate includes CuPy
        # temporaries and allocator fragmentation, both observed to dominate
        # the raw im2col workspace on composed ResNet operators.
        ranking_budget = (
            int(self.gpu.total_mem_bytes * 0.75)
            if stream_weights
            else max(
                384 * 1024 * 1024,
                int(self.gpu.total_mem_bytes * 0.075),
            )
        )
        effective = batch
        effective_layers = conv_layers
        estimated_peak = self.estimate_device_peak_bytes(
            graph,
            effective,
            workspace,
            resident_weight_bytes=resident_weight_bytes,
        )
        while effective > 1 and estimated_peak > ranking_budget:
            effective = max(1, effective // 2)
            effective_layers = self.analyze_graph_convs(graph, effective)
            workspace = max(
                (layer.workspace_bytes for layer in effective_layers),
                default=0,
            )
            estimated_peak = self.estimate_device_peak_bytes(
                graph,
                effective,
                workspace,
                resident_weight_bytes=resident_weight_bytes,
            )

        if effective < batch:
            notes.append(
                f"estimated CuPy peak exceeds ranking budget "
                f"{ranking_budget / (1024**2):.0f} MiB — effective batch {effective}"
            )

        memory_bound = sum(1 for layer in effective_layers if layer.bottleneck == "memory")
        trim_pool = workspace > 256 * 1024 * 1024 or memory_bound >= max(1, len(conv_layers) // 2)

        if memory_bound and conv_layers:
            notes.append(
                f"{memory_bound}/{len(effective_layers)} conv layers memory-bound "
                f"@ batch={effective}"
            )
        if trim_pool:
            notes.append("enable CuPy mempool trim between batches (large im2col)")

        # C3.5 inference graphs are largely sequential; multi-stream rarely wins.
        streams = 1
        # Above roughly 2 MiB, post-op slot copies raise the allocator peak
        # more than the logical reuse saves on the target GPU.  Smaller tensors
        # still exercise the physical lifetime-reuse path.
        slot_limit = 2 * 1024 * 1024
        device_arena_size = (8 if effective_layers else 4) * 1024 * 1024
        compute_s, memory_s, transfer_s, launch_s, dominant = self._roofline_summary(
            graph, effective, effective_layers
        )

        return InferencePlan(
            batch_size=batch,
            effective_batch_size=effective,
            conv_workspace_bytes=workspace,
            max_compute_streams=streams,
            prefetch_distance=1,
            slot_materialization_limit_bytes=slot_limit,
            device_arena_size_bytes=device_arena_size,
            trim_mempool_after_batch=trim_pool,
            stream_weights=stream_weights,
            total_weight_bytes=total_weight_bytes,
            resident_weight_bytes=resident_weight_bytes,
            estimated_peak_device_bytes=estimated_peak,
            estimated_compute_s=compute_s,
            estimated_memory_s=memory_s,
            estimated_h2d_s=transfer_s,
            estimated_launch_s=launch_s,
            dominant_bottleneck=dominant,
            gpu=self.gpu,
            aec=self.aec,
            conv_layers=effective_layers,
            notes=notes,
        )


def _pair(value, default: int = 1) -> Tuple[int, int]:
    if value is None:
        return default, default
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return int(value[0]), int(value[0])
        return int(value[0]), int(value[1])
    return int(value), int(value)


# Process-wide singleton (re-probes GPU on first use).
_MODEL: Optional[PerformanceModel] = None


def get_model(device_id: int = 0) -> PerformanceModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = PerformanceModel(device_id=device_id)
    return _MODEL


def plan_inference(graph: Graph, batch_size: Optional[int] = None) -> InferencePlan:
    return get_model().plan_inference(graph, batch_size)


# Backward-compatible aliases (avoid H200-specific naming).
NvidiaGpuSpec = RuntimeGpuSpec
DEFAULT_GPU = RuntimeGpuSpec.fallback()
