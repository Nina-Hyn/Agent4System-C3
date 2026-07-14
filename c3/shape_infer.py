"""Static shape and dtype inference for C3 memory planning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .ir import Graph, Node
from .onnx_proto import ONNX_DTYPE_TO_NUMPY


def _resolve_dim(value: Any, batch: int) -> int:
    if value is None:
        return batch
    if isinstance(value, str):
        return batch
    return int(value)


def _input_shapes(graph: Graph, batch: int) -> Tuple[Dict[str, Tuple[int, ...]], Dict[str, np.dtype]]:
    shapes: Dict[str, Tuple[int, ...]] = {}
    dtypes: Dict[str, np.dtype] = {}
    for vi in graph.inputs:
        if vi.shape is None:
            shapes[vi.name] = (batch,)
        else:
            shapes[vi.name] = tuple(_resolve_dim(d, batch) for d in vi.shape)
        dtypes[vi.name] = ONNX_DTYPE_TO_NUMPY.get(vi.elem_type, np.float32)
    for name, arr in graph.initializers.items():
        shapes[name] = tuple(int(v) for v in arr.shape)
        dtypes[name] = arr.dtype
    return shapes, dtypes


def _pair(value, default: int = 1):
    if value is None:
        return default, default
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return int(value[0]), int(value[0])
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _broadcast_shape(*shapes: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shapes:
        return ()
    if len(shapes) == 1:
        return shapes[0]
    try:
        return tuple(int(v) for v in np.broadcast_shapes(*shapes))
    except ValueError:
        return max(shapes, key=lambda shape: (len(shape), int(np.prod(shape) if shape else 1)))


def _constant_value(node: Node) -> Optional[np.ndarray]:
    value = node.attr("value")
    if value is not None and hasattr(value, "array"):
        return np.asarray(value.array)
    if node.attr("value_floats") is not None:
        return np.asarray(node.attr("value_floats"), dtype=np.float32)
    if node.attr("value_ints") is not None:
        return np.asarray(node.attr("value_ints"), dtype=np.int64)
    return None


def _infer_node(
    node: Node,
    env_shape: Dict[str, Tuple[int, ...]],
    constants: Optional[Dict[str, np.ndarray]] = None,
) -> List[Tuple[int, ...]]:
    op = node.op_type
    constants = constants or {}
    inputs = []
    for name in node.inputs:
        if not name:
            continue
        if name not in env_shape:
            raise KeyError(f"missing shape for tensor {name!r} required by {node.name!r}")
        inputs.append(env_shape[name])

    if op == "Flatten":
        x = inputs[0]
        axis = int(node.attr("axis", 1))
        if axis < 0:
            axis += len(x)
        outer = int(np.prod(x[:axis])) if axis else 1
        inner = int(np.prod(x[axis:]))
        return [(outer, inner)]

    if op == "Gemm":
        a, b = inputs[0], inputs[1]
        if int(node.attr("transA", 0)):
            a = (a[-1], a[-2]) if len(a) >= 2 else a
        if int(node.attr("transB", 0)):
            b = (b[-1], b[-2]) if len(b) >= 2 else b
        return [(a[0], b[-1])]

    if op in {"Identity", "Relu", "GlobalAveragePool", "Dropout"}:
        return [inputs[0]]

    if op in {"Add", "Mul", "Div", "Erf"}:
        return [_broadcast_shape(*inputs)]

    if op == "Conv":
        x, w = inputs[0], inputs[1]
        n, _c, h, w_in = x
        cout, _cin, kh, kw = w
        sh, sw = _pair(node.attr("strides"), 1)
        dh, dw = _pair(node.attr("dilations"), 1)
        pads = node.attr("pads") or [0, 0, 0, 0]
        pt, pl, pb, pr = [int(v) for v in pads]
        hp, wp = h + pt + pb, w_in + pl + pr
        out_h = (hp - (dh * (kh - 1) + 1)) // sh + 1
        out_w = (wp - (dw * (kw - 1) + 1)) // sw + 1
        return [(n, cout, out_h, out_w)]

    if op == "Constant":
        value = node.attr("value")
        if value is not None and hasattr(value, "array"):
            return [tuple(int(v) for v in value.array.shape)]
        if node.attr("value_floats") is not None:
            arr = np.asarray(node.attr("value_floats"), dtype=np.float32)
            return [tuple(int(v) for v in arr.shape)]
        if node.attr("value_ints") is not None:
            arr = np.asarray(node.attr("value_ints"), dtype=np.int64)
            return [tuple(int(v) for v in arr.shape)]
        return [()]

    if op == "Gather":
        data, indices = inputs[0], inputs[1]
        axis = int(node.attr("axis", 0))
        if axis < 0:
            axis += len(data)
        return [tuple(data[:axis]) + tuple(indices) + tuple(data[axis + 1:])]

    if op == "MatMul":
        a, b = inputs[0], inputs[1]
        if len(a) == 0 or len(b) == 0:
            return [()]
        if len(a) == 1 and len(b) == 1:
            return [()]
        if len(a) == 1:
            return [(b[-1],)]
        if len(b) == 1:
            return [(a[0],)]
        return [tuple(a[:-1]) + (b[-1],)]

    if op == "Reshape":
        data = inputs[0]
        if len(node.inputs) > 1 and node.inputs[1] in constants:
            requested = [int(v) for v in constants[node.inputs[1]].reshape(-1)]
        elif node.attr("_static_shape") is not None:
            requested = list(node.attr("_static_shape"))
        elif len(node.inputs) > 1 and node.inputs[1] in env_shape:
            requested = list(env_shape[node.inputs[1]])
        else:
            return [data]
        allowzero = int(node.attr("allowzero", 0))
        target = [
            data[i] if dim == 0 and not allowzero else int(dim)
            for i, dim in enumerate(requested)
        ]
        if -1 in target:
            known = int(np.prod([v for v in target if v != -1] or [1]))
            fill = int(np.prod(data)) // known
            target = [fill if v == -1 else v for v in target]
        return [tuple(target)]

    if op == "Transpose":
        x = inputs[0]
        perm = node.attr("perm")
        if perm is None:
            return [tuple(reversed(x))]
        rank = len(x)
        resolved = [int(p) + rank if int(p) < 0 else int(p) for p in perm]
        if len(resolved) != rank or any(p < 0 or p >= rank for p in resolved):
            return [x]
        return [tuple(x[p] for p in resolved)]

    if op == "Split":
        x = inputs[0]
        axis = int(node.attr("axis", 0))
        if axis < 0:
            axis += len(x)
        if node.attr("split") is not None:
            sizes = [int(v) for v in node.attr("split")]
        elif len(node.inputs) > 1 and node.inputs[1] in constants:
            sizes = [int(v) for v in constants[node.inputs[1]].reshape(-1)]
        else:
            part = x[axis] // len(node.outputs)
            sizes = [part] * len(node.outputs)
        return [tuple(list(x[:axis]) + [size] + list(x[axis + 1:])) for size in sizes]

    if op == "Softmax":
        return [inputs[0]]

    if op == "LayerNormalization":
        return [inputs[0]]

    if op in {"BatchNormalization", "BatchNorm"}:
        return [inputs[0]]

    if op.startswith("Fused"):
        subnodes = node.attr("_fused_nodes", [])
        sub_env = dict(env_shape)
        last = inputs[0] if inputs else ()
        for sub in subnodes:
            resolved = [sub_env.get(name, env_shape.get(name, ())) for name in sub.inputs if name]
            if not resolved:
                continue
            sub_env.update(dict(zip(sub.inputs, resolved)))
            outs = _infer_node(sub, sub_env, constants)
            for name, shape in zip(sub.outputs, outs):
                if name:
                    sub_env[name] = shape
            if outs:
                last = outs[-1]
        return [sub_env.get(name, last) for name in node.outputs if name]

    raise NotImplementedError(f"shape inference unsupported for op {op!r}")


def infer_shapes_and_dtypes(
    graph: Graph,
    feeds: Optional[Dict[str, np.ndarray]] = None,
    default_batch: int = 1,
) -> Tuple[Dict[str, Tuple[int, ...]], Dict[str, np.dtype]]:
    if feeds:
        batch = int(next(iter(feeds.values())).shape[0])
    else:
        batch = default_batch

    shapes, dtypes = _input_shapes(graph, batch)
    constants: Dict[str, np.ndarray] = {}
    if feeds:
        for name, arr in feeds.items():
            shapes[name] = tuple(int(v) for v in arr.shape)
            dtypes[name] = arr.dtype

    for node in graph.topological_order():
        if node.op_type == "Reshape" and len(node.inputs) > 1:
            init = graph.initializers.get(node.inputs[1])
            if init is not None:
                node.attrs["_static_shape"] = [int(v) for v in init.reshape(-1)]
            elif node.inputs[1] in constants:
                node.attrs["_static_shape"] = [
                    int(v) for v in constants[node.inputs[1]].reshape(-1)
                ]

        if node.op_type == "Split" and len(node.inputs) > 1:
            init = graph.initializers.get(node.inputs[1])
            if init is not None:
                node.attrs["_static_split"] = [int(v) for v in init.reshape(-1)]
            elif node.inputs[1] in constants:
                node.attrs["_static_split"] = [
                    int(v) for v in constants[node.inputs[1]].reshape(-1)
                ]

        if node.op_type == "Constant":
            value = _constant_value(node)
            if value is not None:
                for out_name in node.outputs:
                    if out_name:
                        constants[out_name] = value

        out_shapes = _infer_node(node, shapes, constants)
        default_dtype = dtypes.get(node.inputs[0], np.float32) if node.inputs else np.float32
        for out_name, out_shape in zip(node.outputs, out_shapes):
            if not out_name:
                continue
            shapes[out_name] = tuple(int(v) for v in out_shape)
            if out_name not in dtypes:
                dtypes[out_name] = default_dtype

    for vi in graph.outputs:
        if vi.name in shapes:
            dtypes[vi.name] = ONNX_DTYPE_TO_NUMPY.get(vi.elem_type, dtypes.get(vi.name, np.float32))

    return shapes, dtypes


def tensor_nbytes(name: str, shapes: Dict[str, Tuple[int, ...]], dtypes: Dict[str, np.dtype]) -> int:
    if name not in shapes:
        return 0
    shape = shapes[name]
    if not shape:
        return int(np.dtype(dtypes.get(name, np.float32)).itemsize)
    return int(np.prod(shape)) * int(np.dtype(dtypes.get(name, np.float32)).itemsize)
