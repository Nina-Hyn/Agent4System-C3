# C3：统一 IR、图优化、内存调度与 CUDA 推理

本项目用**一套统一 Graph IR** 打通「ONNX 解析 → IR → CUDA FP32 算子执行 → 结果落盘」的闭环，
覆盖 C3.1（计算图解析与 DAG 导出）、C3.2（算子分解与内核选择）、
C3.3（算子融合与图优化）、C3.4（内存规划与调度）和 C3.5（端到端推理）。

已支持全部 **17 种** ONNX 算子，以及 **四个** 公开模型：MLP、ResNet-18、Transformer、BigFormer。

## 环境与依赖

官方评测环境（见赛题 Q&A）：

| 组件 | 版本 |
|------|------|
| OS | Linux，Python 3.12 |
| CUDA / driver | 12.8 / 580 |
| CuPy | 14.1.1（镜像预装，**勿在 requirements.txt 中重装**） |
| GPU | H200 MIG 1g.18gb（约 16 GB） |

本地仅额外安装：

```bash
pip install -r requirements.txt
```

## 正式提交命令模板

报名时须提交以下模板（与 `spec.md` 一致）：

```bash
# C3.1 计算图解析
python export_dag.py --onnx {onnx} --output {output}

# C3.5 持久化 worker（不带任务参数）
python3 infer_worker.py
```

C3.5 worker 启动后向 stdout 输出 `READY`，评测机经 stdin 逐行下发任务 JSON：

```json
{"onnx":"<model.onnx>","input":"<input_dir>","output":"<output_dir>","batch_size":256}
```

协议细节见赛题 `C35_WORKER_PROTOCOL.md`。日志须写 stderr，stdout 仅用于 `READY` 与结果行。

## 目录结构

```
C3/
├── c3/                      # 核心库（IR、算子、融合、内存、执行器）
├── export_dag.py            # C3.1 CLI
├── infer_worker.py          # C3.5 官方 worker 入口（正式评测）
├── infer.py                 # C3.5 独立 CLI（本地诊断）
├── bench_c32.py             # C3.2 自评分
├── bench_c33_c34.py         # C3.3/C3.4 自评分
├── bench_worker_protocol.py # C3.5 协议自测（2 warmup + 5 timed）
├── bench_c35.py             # C3.5 短版精度/耗时回归
├── bench_perf_model.py      # Performance Model 报告
├── requirements.txt
└── output/                  # 自测报告（JSON/MD，不含模型权重）
```

**请勿**将 BigFormer 权重（约 19 GB）或赛题 `testcases/` 打入本仓库；评测机自带官方数据（容器内 `/workspace/C3/testcases`）。

## 本地自测

将 `<TESTCASES>` 替换为官方资料包路径，例如容器内 `/workspace/C3/testcases` 或
`Track-C/C3-scheduler/testcases/release_to_competitors`（需自行准备 BigFormer 权重）。

### C3.1

```bash
python export_dag.py \
  --onnx <TESTCASES>/models/mlp_v1.onnx \
  --output ./output/mlp_v1_dag.json
```

### C3.2 / C3.3 / C3.4

```bash
python bench_c32.py --models-dir <TESTCASES>/models \
  --output ./output/c32_latest.json

python bench_c33_c34.py --release-dir <TESTCASES> \
  --samples 2 --output ./output/c33_c34_latest.json
```

### C3.5 官方协议（推荐）

```bash
python bench_worker_protocol.py \
  --release-dir <TESTCASES> \
  --output-dir ./output/worker_verify \
  --batch-size 256 --warmups 2 --repeats 5
```

### C3.5 独立 CLI（诊断）

```bash
python infer.py \
  --onnx <TESTCASES>/models/resnet_v1.onnx \
  --input <TESTCASES>/testdata/c35/resnet_v1/input \
  --output ./output/resnet_run --batch-size 256
```

## 自测结果摘要

环境：H200 MIG 1g.18gb，CuPy 14.1.1。C3.5 使用 worker 协议 **2 warmup + 5 timed，取中位数**。
完整数据见 `output/C3_RESULTS.md` 与 `output/c35_worker_protocol_report.json`。

| 模型 | 样本 | batch | 计时中位数 | max_abs_diff | 准确率 | 峰值显存* |
|------|-----:|------:|-----------:|-------------:|--------|----------:|
| mlp_v1 | 10000 | 256 | 0.026 s | 1.5e-5 | 98.35% | 279 MiB |
| resnet_v1 | 10000 | 256 | **4.137 s** | 8.6e-6 | 93.51% | **749 MiB** |
| transformer_v1 | 10000 | 256 | 0.311 s | 3.0e-5 | — | 327 MiB |
| bigformer_v1 | 512 | 256 | **25.074 s** | 7.9e-4 | — | **3640 MiB** |

\* 本机 NVML 进程查询无权限，显存为 CUDA 设备峰值代理；正式评测以 NVML 20 ms 采样为准。

| 子任务 | 自评分 | 报告 |
|--------|-------:|------|
| C3.2 | 15/15 | `output/c32_latest.json` |
| C3.3 | 15/15 | `output/c33_c34_latest.json` |
| C3.4 | 10/10 | `output/c33_c34_latest.json` |
| C3.5 门槛 | 15/15 | 四模型精度/准确率全通过 |

C3.5 **时间 25 分 + 显存 10 分**按全体相对排名计分（ResNet 20% + BigFormer 80%），上表不代表最终名次。

## 设计要点

- **零 onnx 包解析**：`c3/onnx_proto.py` 直接解码 protobuf；BigFormer external data 用 mmap，不复制 18 GiB 权重。
- **CuPy-only 数值**：无 PyTorch 运行时依赖；Conv 以 im2col + cuBLAS GEMM 为主，薄层可选 direct kernel。
- **BigFormer 显存卸载**：权重分层 H2D + 窗口常驻，峰值约 3.6 GB（16 GB MIG 可跑通）。
- **C3.2–C3.4**：四精度路由、五类融合、设备内存池、slot 复用、权重预取、多 compute stream。
- **Performance Model**：运行时探测 GPU，自动调节 batch、workspace、arena 与 trim 策略。
