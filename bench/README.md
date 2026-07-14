# 本地自测脚本（评测机不调用）

在仓库根目录运行，例如：

```bash
python bench/bench_worker_protocol.py --release-dir /workspace/C3/testcases \
  --output-dir ./output/verify --batch-size 256 --warmups 2 --repeats 5

python bench/bench_c32.py --models-dir /workspace/C3/testcases/models \
  --output ./output/c32_latest.json

python bench/bench_c33_c34.py --release-dir /workspace/C3/testcases \
  --samples 2 --output ./output/c33_c34_latest.json
```

| 脚本 | 用途 |
|------|------|
| `bench_worker_protocol.py` | 模拟官方 C3.5 Worker 协议 |
| `bench_c32.py` | C3.2 自评分 |
| `bench_c33_c34.py` | C3.3/C3.4 自评分 |
| `bench_c35.py` | C3.5 短版 GPU 回归 |
| `bench_perf_model.py` | Performance Model 报告 |
| `evaluate_c35_full.py` | 用 `infer.py` 跑四模型完整诊断 |

结果摘要见 `output/C3_RESULTS.md`。
