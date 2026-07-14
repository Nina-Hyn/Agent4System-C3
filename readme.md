# C3 算子调度与模型部署

框架源码位于 `src/`。评测机以 `C3/` 为工作目录执行。

依赖（官方镜像已预装 CuPy 14.1.1，勿重装 cupy 轮子）：

```bash
pip install -r src/requirements.txt
```

## C3.1 计算图解析

```bash
python src/export_dag.py --onnx {onnx} --output {output}
```

## C3.5 模型推理（持久化 worker）

```bash
python src/infer_worker.py
```

启动后向 stdout 输出一行 `READY`；评测机经 stdin 下发任务 JSON，stdout 仅回复结果行，日志写 stderr。每个模型使用独立 worker 进程（2 次 warmup + 5 次计时）。
