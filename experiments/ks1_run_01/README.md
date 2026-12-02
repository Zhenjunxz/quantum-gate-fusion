# 匡时一号大规模 CPU 实验

2026 年 11 月 29 日在上海财经大学匡时一号的 Linux 开发实例上比较两个 Hadamard 门逐门执行与融合执行。两种方法对同一份 `complex128` 状态向量执行等价变换，目标位为 0 和 1，随机种子为 42。

| 量子比特 | Baseline 中位耗时（ms） | Fusion 中位耗时（ms） | 加速比 | 重复轮数 / 预热轮数 |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 83.310 | 52.662 | 1.582× | 3 / 1 |
| 28 | 1299.602 | 788.229 | 1.649× | 20 / 10 |
| 30 | 5153.985 | 3147.380 | 1.638× | 20 / 10 |
| 31 | 10435.854 | 6383.389 | 1.635× | 20 / 10 |

24 比特是试跑。加速比取两个方法各自的中位耗时之比。31 比特的完整状态比较通过，相对 L2 误差约为 `2.10e-16`，该规模需要两份各 32 GiB 的状态数组。32 比特的可用内存约 127.5 GiB，低于预检要求的 140.8 GiB，未进入计时。

## 代码版本与测量口径

实验加载 [PR #9 的固定提交](https://github.com/Zhenjunxz/quantum-gate-fusion/commit/f62cd78884e84bb158638f00f39ca71b969e308c)中的 `baseline._baseline_targets_kernel` 和 `fusion._fusion_kernel`。扩展脚本执行 280 项独立 Kronecker 参照检查，并在每个规模上比较完整输出状态。基准在 CPU 上串行执行，用两份预分配数组交替测量顺序。JIT 编译、输入复制、预热和正确性验证都在计时区间之外。

实验报告记录的环境为 Python 3.12.12、NumPy 2.5.5、Numba 0.68.1 和 llvmlite 0.50.0。CPU 型号和亲和性仍需用服务器的原始环境记录核对。`LOCAL_VALIDATION.txt` 来自此前的小规模代码包验证。

## 结果来源

[`reported_summary.csv`](reported_summary.csv)转录自《量子门融合实验报告》31 比特版的第 1、2 节，保留报告精度。逐轮计时、四分位数及原始 `environment.json` 尚未取得。服务器原始输出目录如下，时间为 UTC。

| 量子比特 | `results/` 下的运行目录 |
| ---: | --- |
| 24 | `run_20261129T113007_076807Z` |
| 28 | `run_20261129T113032_683169Z` |
| 30 | `run_20261129T113226_391986Z` |
| 31 | `run_20261129T114626_669488Z` |

## 在 Linux 上复现

从仓库根目录运行以下命令。先检查内存预估和正确性，再选择硬件能够容纳的规模。

```bash
cd experiments/ks1_run_01
bash setup.sh
bash fetch_original.sh
bash run_large.sh --upstream upstream --self-test
bash run_large.sh --plan --ns 24 28 30 31 32
```

```bash
bash run_large.sh --upstream upstream --ns 24 --repeats 3 --warmup-iterations 1
for n in 28 30 31; do
    bash run_large.sh --upstream upstream --ns "$n" --repeats 20 --warmup-iterations 10
done
```

每次运行在 `results/run_*` 下生成 `raw_timings.csv`、`summary.csv` 和 `environment.json`。
