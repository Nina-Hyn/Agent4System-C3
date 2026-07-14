"""Zero-dependency ONNX protobuf reader.

The evaluation environment has no network access, so instead of relying on the
heavy ``onnx`` package we decode the ONNX ModelProto directly from its
protobuf wire format. Only ``numpy`` is required (to materialise tensors).

We implement a small generic protobuf wire-format decoder and then interpret
the relevant ONNX message field numbers (which are part of the stable
``onnx.proto`` schema, opset independent).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# ONNX TensorProto.DataType -> numpy dtype
# ---------------------------------------------------------------------------
ONNX_DTYPE_TO_NAME = {
    0: "UNDEFINED",
    1: "FLOAT",
    2: "UINT8",
    3: "INT8",
    4: "UINT16",
    5: "INT16",
    6: "INT32",
    7: "INT64",
    8: "STRING",
    9: "BOOL",
    10: "FLOAT16",
    11: "DOUBLE",
    12: "UINT32",
    13: "UINT64",
    14: "COMPLEX64",
    15: "COMPLEX128",
    16: "BFLOAT16",
}

ONNX_DTYPE_TO_NUMPY = {
    1: np.float32,
    2: np.uint8,
    3: np.int8,
    4: np.uint16,
    5: np.int16,
    6: np.int32,
    7: np.int64,
    9: np.bool_,
    10: np.float16,
    11: np.float64,
    12: np.uint32,
    13: np.uint64,
    14: np.complex64,
    15: np.complex128,
}


# ---------------------------------------------------------------------------
# Generic protobuf wire decoder
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    """Read a base-128 varint from ``buf`` starting at ``pos``."""
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    return result, pos


def parse_message(buf: bytes) -> Dict[int, List[Tuple[int, Any]]]:
    """Decode a protobuf message into ``{field_number: [(wire_type, value)]}``.

    ``value`` is:
      * wire type 0 (varint): int
      * wire type 1 (64-bit): 8 raw bytes
      * wire type 2 (length-delimited): bytes
      * wire type 5 (32-bit): 4 raw bytes
    """
    fields: Dict[int, List[Tuple[int, Any]]] = {}
    pos = 0
    n = len(buf)
    while pos < n:
        key, pos = _read_varint(buf, pos)
        field_no = key >> 3
        wire_type = key & 0x7
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos)
        elif wire_type == 1:  # 64-bit
            val = buf[pos:pos + 8]
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos)
            val = buf[pos:pos + length]
            pos += length
        elif wire_type == 5:  # 32-bit
            val = buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
        fields.setdefault(field_no, []).append((wire_type, val))
    return fields


def _get_last(fields, field_no):
    entries = fields.get(field_no)
    return entries[-1][1] if entries else None


def _get_all(fields, field_no):
    return [v for _, v in fields.get(field_no, [])]


def _decode_packed_varints(raw: bytes) -> List[int]:
    out = []
    pos = 0
    while pos < len(raw):
        v, pos = _read_varint(raw, pos)
        out.append(v)
    return out


def _read_int_field(fields, field_no) -> List[int]:
    """Read a repeated int field that may be packed or unpacked."""
    out: List[int] = []
    for wt, val in fields.get(field_no, []):
        if wt == 0:  # single varint
            out.append(val)
        elif wt == 2:  # packed
            out.extend(_decode_packed_varints(val))
    return out


def _zigzag_to_signed(values: List[int]) -> List[int]:
    # ONNX uses plain int64 (not zigzag) for its int fields; keep as-is but
    # interpret two's complement for negative dims stored as large varints.
    out = []
    for v in values:
        if v >= (1 << 63):
            v -= (1 << 64)
        out.append(v)
    return out


def _to_str(b) -> str:
    if b is None:
        return ""
    if isinstance(b, bytes):
        return b.decode("utf-8", errors="replace")
    return str(b)


# ---------------------------------------------------------------------------
# ONNX message interpreters
# ---------------------------------------------------------------------------
class TensorProto:
    """Materialised ONNX initializer/attribute tensor."""

    __slots__ = ("name", "data_type", "dims", "array")

    def __init__(self, name: str, data_type: int, dims: List[int], array: np.ndarray):
        self.name = name
        self.data_type = data_type
        self.dims = dims
        self.array = array


def _parse_external_data(fields) -> Dict[str, str]:
    """Decode TensorProto.external_data StringStringEntryProto records."""
    entries: Dict[str, str] = {}
    for entry_buf in _get_all(fields, 13):
        entry = parse_message(entry_buf)
        key = _to_str(_get_last(entry, 1))
        value = _to_str(_get_last(entry, 2))
        if key:
            entries[key] = value
    return entries


def _parse_tensor(buf: bytes, base_dir: "Path | None" = None) -> TensorProto:
    f = parse_message(buf)
    dims = _zigzag_to_signed(_read_int_field(f, 1))
    data_type = _get_last(f, 2) or 0
    name = _to_str(_get_last(f, 8))
    raw_data = _get_last(f, 9)
    external_data = _parse_external_data(f)

    np_dtype = ONNX_DTYPE_TO_NUMPY.get(data_type)

    if external_data.get("location"):
        if base_dir is None:
            raise ValueError(
                f"external tensor {name!r} cannot be resolved without a model directory"
            )
        if np_dtype is None:
            raise ValueError(
                f"external tensor {name!r} has unsupported dtype {data_type}"
            )
        location = Path(external_data["location"])
        data_path = location if location.is_absolute() else base_dir / location
        offset = int(external_data.get("offset", "0") or 0)
        count = int(np.prod(dims, dtype=np.int64)) if dims else 1
        expected_bytes = count * np.dtype(np_dtype).itemsize
        declared_bytes = int(external_data.get("length", str(expected_bytes)))
        if declared_bytes < expected_bytes:
            raise ValueError(
                f"external tensor {name!r} declares {declared_bytes} bytes, "
                f"needs {expected_bytes}"
            )
        # A read-only memmap keeps BigFormer (~18 GiB fp32 weights) out of
        # process RSS and lets the executor stream one layer to the GPU at a time.
        array = np.memmap(
            data_path,
            mode="r",
            dtype=np_dtype,
            offset=offset,
            shape=tuple(int(d) for d in dims) if dims else (),
            order="C",
        )
    elif raw_data is not None and len(raw_data) > 0:
        if data_type == 16:  # BFLOAT16 stored as uint16 bit pattern
            u16 = np.frombuffer(raw_data, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            array = u32.view(np.float32)
        elif np_dtype is not None:
            array = np.frombuffer(raw_data, dtype=np_dtype).copy()
        else:
            array = np.frombuffer(raw_data, dtype=np.uint8).copy()
    else:
        # Typed data fields (proto3 packed repeated scalars).
        array = _parse_typed_tensor_data(f, data_type)

    if dims and not isinstance(array, np.memmap):
        array = array.reshape([int(d) for d in dims])
    elif array.size == 1:
        array = array.reshape(())
    return TensorProto(name, data_type, [int(d) for d in dims], array)


def _decode_packed_floats(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4").copy()


def _decode_packed_doubles(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f8").copy()


def _parse_typed_tensor_data(fields, data_type: int) -> np.ndarray:
    # float_data=4, int32_data=5, int64_data=7, double_data=10, uint64_data=11
    if data_type in (1,):  # FLOAT
        vals = []
        for wt, val in fields.get(4, []):
            if wt == 5:
                vals.append(struct.unpack("<f", val)[0])
            elif wt == 2:
                vals.extend(_decode_packed_floats(val).tolist())
        return np.asarray(vals, dtype=np.float32)
    if data_type in (11,):  # DOUBLE
        vals = []
        for wt, val in fields.get(10, []):
            if wt == 1:
                vals.append(struct.unpack("<d", val)[0])
            elif wt == 2:
                vals.extend(_decode_packed_doubles(val).tolist())
        return np.asarray(vals, dtype=np.float64)
    if data_type in (7,):  # INT64
        vals = _read_int_field(fields, 7)
        return np.asarray(_zigzag_to_signed(vals), dtype=np.int64)
    if data_type in (6, 3, 5, 2, 4, 9):  # INT32 family / small ints / bool
        vals = _read_int_field(fields, 5)
        np_dtype = ONNX_DTYPE_TO_NUMPY.get(data_type, np.int32)
        return np.asarray(vals, dtype=np_dtype)
    if data_type in (12, 13):  # UINT32 / UINT64
        vals = _read_int_field(fields, 11)
        np_dtype = ONNX_DTYPE_TO_NUMPY.get(data_type, np.uint64)
        return np.asarray(vals, dtype=np_dtype)
    if data_type in (10, 16):  # FLOAT16 / BFLOAT16 stored in int32_data
        vals = _read_int_field(fields, 5)
        u16 = np.asarray(vals, dtype=np.uint16)
        if data_type == 10:
            return u16.view(np.float16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    return np.asarray([], dtype=np.float32)


# Attribute type enum
ATTR_FLOAT, ATTR_INT, ATTR_STRING, ATTR_TENSOR, ATTR_GRAPH = 1, 2, 3, 4, 5
ATTR_FLOATS, ATTR_INTS, ATTR_STRINGS, ATTR_TENSORS, ATTR_GRAPHS = 6, 7, 8, 9, 10


def _parse_attribute(buf: bytes) -> Tuple[str, Any]:
    f = parse_message(buf)
    name = _to_str(_get_last(f, 1))
    atype = _get_last(f, 20)

    def has(field_no):
        return field_no in f and len(f[field_no]) > 0

    # Explicit type wins; otherwise infer from present fields.
    if atype == ATTR_FLOAT or (atype is None and has(2)):
        raw = _get_last(f, 2)
        return name, struct.unpack("<f", raw)[0] if raw is not None else 0.0
    if atype == ATTR_INT or (atype is None and has(3)):
        vals = _read_int_field(f, 3)
        return name, _zigzag_to_signed(vals)[0] if vals else 0
    if atype == ATTR_STRING or (atype is None and has(4)):
        return name, _to_str(_get_last(f, 4))
    if atype == ATTR_TENSOR or (atype is None and has(5)):
        raw = _get_last(f, 5)
        return name, _parse_tensor(raw) if raw is not None else None
    if atype == ATTR_FLOATS or (atype is None and has(7)):
        vals = []
        for wt, val in f.get(7, []):
            if wt == 5:
                vals.append(struct.unpack("<f", val)[0])
            elif wt == 2:
                vals.extend(_decode_packed_floats(val).tolist())
        return name, [float(v) for v in vals]
    if atype == ATTR_INTS or (atype is None and has(8)):
        return name, _zigzag_to_signed(_read_int_field(f, 8))
    if atype == ATTR_STRINGS or (atype is None and has(9)):
        return name, [_to_str(v) for v in _get_all(f, 9)]
    if atype == ATTR_GRAPH or (atype is None and has(6)):
        return name, None  # subgraphs unsupported for the target models
    return name, None


def _parse_dim(buf: bytes):
    f = parse_message(buf)
    dim_value = _get_last(f, 1)
    dim_param = _get_last(f, 2)
    if dim_param is not None:
        return _to_str(dim_param)
    if dim_value is not None:
        return int(_zigzag_to_signed([dim_value])[0])
    return None  # unknown dimension


def _parse_tensor_shape(buf: bytes):
    f = parse_message(buf)
    return [_parse_dim(d) for d in _get_all(f, 1)]


def _parse_type_proto(buf: bytes):
    f = parse_message(buf)
    tensor_type = _get_last(f, 1)  # TypeProto.Tensor
    if tensor_type is None:
        return {"elem_type": 0, "shape": None}
    tf = parse_message(tensor_type)
    elem_type = _get_last(tf, 1) or 0
    shape_buf = _get_last(tf, 2)
    shape = _parse_tensor_shape(shape_buf) if shape_buf is not None else None
    return {"elem_type": int(elem_type), "shape": shape}


def _parse_value_info(buf: bytes):
    f = parse_message(buf)
    name = _to_str(_get_last(f, 1))
    type_buf = _get_last(f, 2)
    tinfo = _parse_type_proto(type_buf) if type_buf is not None else {"elem_type": 0, "shape": None}
    return {"name": name, "elem_type": tinfo["elem_type"], "shape": tinfo["shape"]}


def _parse_node(buf: bytes):
    f = parse_message(buf)
    inputs = [_to_str(v) for v in _get_all(f, 1)]
    outputs = [_to_str(v) for v in _get_all(f, 2)]
    name = _to_str(_get_last(f, 3))
    op_type = _to_str(_get_last(f, 4))
    domain = _to_str(_get_last(f, 7))
    attrs: Dict[str, Any] = {}
    for a in _get_all(f, 5):
        an, av = _parse_attribute(a)
        attrs[an] = av
    return {
        "name": name,
        "op_type": op_type,
        "domain": domain,
        "inputs": inputs,
        "outputs": outputs,
        "attrs": attrs,
    }


class OnnxModel:
    """Lightweight decoded ONNX model."""

    def __init__(self, graph_inputs, graph_outputs, nodes, initializers, opset):
        self.graph_inputs = graph_inputs      # list of value-info dicts
        self.graph_outputs = graph_outputs    # list of value-info dicts
        self.nodes = nodes                    # list of node dicts
        self.initializers = initializers      # dict name -> TensorProto
        self.opset = opset                    # list of (domain, version)


def load_model(path: str) -> OnnxModel:
    with open(path, "rb") as fh:
        data = fh.read()
    model_fields = parse_message(data)

    opset = []
    for op_buf in _get_all(model_fields, 8):
        of = parse_message(op_buf)
        domain = _to_str(_get_last(of, 1))
        version = _get_last(of, 2) or 0
        opset.append((domain, int(version)))

    graph_buf = _get_last(model_fields, 7)
    if graph_buf is None:
        raise ValueError("ONNX model has no graph")
    gf = parse_message(graph_buf)

    nodes = [_parse_node(n) for n in _get_all(gf, 1)]
    initializers = {}
    base_dir = Path(path).resolve().parent
    for t_buf in _get_all(gf, 5):
        t = _parse_tensor(t_buf, base_dir=base_dir)
        initializers[t.name] = t
    graph_inputs = [_parse_value_info(v) for v in _get_all(gf, 11)]
    graph_outputs = [_parse_value_info(v) for v in _get_all(gf, 12)]

    return OnnxModel(graph_inputs, graph_outputs, nodes, initializers, opset)
