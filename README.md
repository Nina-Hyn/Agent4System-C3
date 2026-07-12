# C3：统一 IR + FP32 端到端推理

本项目用**一套统一 Graph IR** 打通「ONNX 解析 → IR → FP32 算子执行 → 结果落盘」的闭环，
覆盖 C3.1（计算图解析与 DAG 导出）与 C3.5（端到端推理）。

> - 阶段一（MLP / MNIST）：`Flatten`、`Gemm`、`Relu`。
> - 阶段二（ResNet-18 / CIFAR-10）：新增 `Conv`、`Add`、`GlobalAveragePool`。
> - 阶段三（Transformer）：新增 `Gather`、`LayerNormalization`、`MatMul`、`Constant`、
>   `Split`、`Reshape`、`Transpose`、`Div`、`Softmax`、`Erf`、`Mul`。

已支持全部 17 种算子：`Add`、`Constant`、`Conv`、`Div`、`Erf`、`Flatten`、`Gather`、`Gemm`、
`GlobalAveragePool`、`LayerNormalization`、`MatMul`、`Mul`、`Relu`、`Reshape`、`Softmax`、
`Split`、`Transpose`。

## 设计要点

- **零重依赖解析**：评测环境无网络，因此不依赖 `onnx` 包，`c3/onnx_proto.py` 直接按
  protobuf wire format 解码 ONNX ModelProto，运行期仅需 `numpy`。
- **统一 IR**（`c3/ir.py`）：`Graph`（inputs / outputs / nodes / initializers）+ `Node` + `ValueInfo`，
  所有子任务共用。`initializer`（常量权重）与真正的模型输入严格分离。
- **动态 batch**：执行按输入张量第 0 维自然支持任意批量；`infer.py` 支持 `--batch-size` 分批并
  **保持样本顺序**。
- **FP32 正确性**：所有算子在 float32 下计算，输出统一转 `float32`。
- **Gemm 语义完整**：支持 `alpha`、`beta`、`transA`、`transB`。

## 目录结构

```
C3/
├── c3/
│   ├── onnx_proto.py   # 零依赖 ONNX protobuf 解码器
│   ├── ir.py           # 统一 Graph IR
│   ├── importer.py     # ONNX -> IR（分离 initializer 与输入）
│   ├── ops.py          # FP32 算子实现 + 注册表（Flatten/Gemm/Relu）
│   ├── executor.py     # 拓扑执行器
│   ├── dag_export.py   # C3.1 DAG JSON 导出
│   └── io_utils.py     # manifest.json + .npy 读写
├── export_dag.py       # C3.1 CLI
├── infer.py            # C3.5 CLI
├── requirements.txt
└── out/                # 运行结果归档（DAG + logits + self_check.json）
    ├── mlp_v1/
    └── resnet_v1/
```

## 命令行接口

C3.1 计算图解析：

```bash
python export_dag.py --onnx {onnx} --output {output}
```

C3.5 端到端推理：

```bash
python infer.py --onnx {onnx} --input {input} --output {output} --batch-size 256
```

## 自测结果

| 模型 | 精度 `allclose(1e-3)` | max_abs_diff | 准确率 top-1（门槛） |
|------|------|------|------|
| mlp_v1 | 通过 | ≈ 1.5e-5 | 98.35%（≥ 98%） |
| resnet_v1 | 通过 | ≈ 5.7e-6 | 93.51%（≥ 85%） |
| transformer_v1 | 通过 | ≈ 2.7e-5 | 无门槛（合成序列任务） |

> 说明：Conv 采用最朴素但正确的 im2col + FP32 matmul 实现，正确性优先；
> resnet_v1 全量 10000 样本推理约 5 分钟，transformer_v1 约 16 秒；性能优化留待后续阶段。

复现（以 transformer 为例）：

```bash
python infer.py \
  --onnx  <.../models/transformer_v1.onnx> \
  --input <.../testdata/c35/transformer_v1/input> \
  --output ./out --batch-size 256
```
