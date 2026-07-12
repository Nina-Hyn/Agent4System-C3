# 运行结果归档（自测产物）

本目录保存用官方公开调试数据（`.../release_to_competitors/testdata/c35/`）运行本项目得到的产物。

```
out/
├── self_check.json        # 精度/准确率自测汇总（对照官方 golden + labels + thresholds）
├── mlp_v1/
│   ├── dag.json           # C3.1：export_dag.py 导出的 DAG
│   ├── logits.npy         # C3.5：infer.py 推理输出 [10000, 10] float32
│   └── manifest.json      # 输出清单（与输入同结构）
├── resnet_v1/
│   ├── dag.json
│   ├── logits.npy
│   └── manifest.json
└── transformer_v1/
    ├── dag.json
    ├── logits.npy         # [10000, 18, 14] float32
    └── manifest.json
```

## 自测结果（对照官方 golden）

| 模型 | 精度 `allclose` | max_abs_diff | 准确率（门槛） | 样本数 |
|------|------|------|------|------|
| mlp_v1 | 通过 | 1.53e-5 | 98.35%（≥ 98%） | 10000 |
| resnet_v1 | 通过 | 5.72e-6 | 93.51%（≥ 85%） | 10000 |
| transformer_v1 | 通过 | 2.70e-5 | 无门槛 | 10000 |

## 复现命令

```bash
# C3.1 DAG 导出
python export_dag.py --onnx <model.onnx> --output out/<model>/dag.json

# C3.5 端到端推理
python infer.py --onnx <model.onnx> --input <input_dir> --output out/<model> --batch-size 256
```
