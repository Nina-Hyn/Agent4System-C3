# C3 算子调度与模型部署

ONNX → 统一 IR → CuPy CUDA 推理，覆盖 C3.1–C3.5（含 BigFormer external data 流式加载）。

## 运行环境

目标平台为赛题官方镜像：Linux、Python 3.12、CUDA 12.8、**CuPy 14.1.1（已预装，勿重装 cupy 轮子）**、NVIDIA GPU。

```bash
pip install -r requirements.txt
```

在仓库根目录执行下列命令。

## 正式提交命令模板

与 `spec.md` 一致，评测机将按占位符填入路径：

**C3.1 计算图解析**

```bash
python export_dag.py --onnx {onnx} --output {output}
```

**C3.5 持久化 worker**（启动命令不带任务参数）

```bash
python3 infer_worker.py
```

Worker 初始化完成后向 stdout 输出一行 `READY`；评测机经 stdin 下发任务（一行 JSON），stdout 仅回复结果行，日志写 stderr。协议见赛题 `C35_WORKER_PROTOCOL.md`。

## 本地自测（可选）

官方 testcases 在容器 `/workspace/C3/testcases`。可用本仓库脚本自测：

```bash
python bench/bench_worker_protocol.py --release-dir /workspace/C3/testcases \
  --output-dir ./output/verify --batch-size 256 --warmups 2 --repeats 5
```

更多自测脚本见 `bench/README.md`。自测数据与分数摘要见 `output/C3_RESULTS.md`。
