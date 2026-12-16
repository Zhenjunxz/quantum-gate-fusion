# Jetson 双 Hadamard 门融合实验归档

本目录保存课程报告使用的 Jetson 原始测量记录、硬件环境、采集源码和复算入口。数据来自一台 Jetson，主要实验固定 CPU 5、15 W 模式和 `complex128`。测量内核基于 [集成提交 f62cd78](https://github.com/Zhenjunxz/quantum-gate-fusion/commit/f62cd78884e84bb158638f00f39ca71b969e308c)，`source/` 保留实测源码快照和板端驱动。

## 数据

[raw-data.zip](raw-data.zip) 内有以下批次。CSV、JSONL 的测量记录按原字节保存。环境 JSON 保留技术参数和源码哈希，原主机路径已删除或改成目录名，开机标识已用归档内的编号代替。设备离线期间的日历时钟有偏差，窗口对齐使用同次开机内的单调时钟。

| 归档内目录 | 内容 |
|---|---|
| `completed/results/timing-*`、`pmu-*` | 实验一。正文 Baseline 与仓库 Fusion 有 13,320 条计时、6,660 对。计时原表另保留 6,660 条同算术对照。主比较有 2,240 条独立窗口 PMU 记录，其中 1,840 条可用，失败原因保留在 `status`。PMU 原表另有对照负载。 |
| `experiment2-original/results/formula-*` | 实验二初测。`n=22`、`(1,5)` 和 `(4,8)`，两种公式 × 两种准备方式，共 768 条计时、2,880 条另行采集的 PMU 记录。 |
| `experiment2-paired-run/results/paired-*` | 实验二同次补测。6,048 次内核调用、10,080 条有效事件。每条通过 `trial_id` 连回该次调用；各 PMU 事件组分别运行。附核频和温度快照。 |
| `telemetry/results/telemetry-*` | 正式板级遥测复测。4,117 个样本、32 个负载窗口和 4 个空闲窗口。 |

实验一计时按 `experiment,n,q1,q2,cache_policy,seed,repeat` 配对，以 `ns_per_call` 或 `end_ns-start_ns` 取每次耗时。PMU 窗口以 `count/calls` 计算每调用计数。实验二的 Staged、Expanded 是共享遍历流程的两个对照内核，Expanded 使用仓库 Fusion 的展开公式。扫描在内核窗口前对独立 32 MiB 缓冲区进行读改写。缓存计数按事件语义解释，逻辑数组读写量按算法计算。遥测按 `VDD_IN` 瞬时功率估算模块输入能耗。

## 从原始数据复算

Python 3.10+，只需标准库。从本目录执行：

```sh
python rebuild.py ./recomputed
```

脚本检查数据包和源码校验值，从冻结输入重建任务 3 的四张 Jetson 表，以及报告采用的端点补齐法能耗窗口表。四张任务 3 表分别为 `jetson_timing_by_seed.csv`、`jetson_pmu_by_seed.csv`、`jetson_scan_by_seed.csv`、`jetson_legacy_by_seed.csv`。能耗输出为 `jetson_energy_windows.csv`，保留采样覆盖率、样本数和每调用能耗。另可解压 ZIP 直接检查各批原表与 `SHA256SUMS`。

## 在 Jetson 上重采

实测环境为 Linux 5.15.148-tegra、Python 3.10.12、NumPy 1.26.4、Numba 0.61.2。以下是种子 42 的运行入口，其他种子同理。PMU 需设备支持对应事件及本地计数权限，软件保留权限或事件不可用状态。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4 numba==0.61.2
python source/jetson_benchmark.py --suite timing --repeats 30 --seed 42 --cpu 5 --scrub-mib 32 --shuffle-cases --output new-timing-42
python source/jetson_benchmark.py --suite profile --pmu --repeats 1 --seconds 0.10 --case-plan source/formal_pmu_cases.json --cpu 5 --seed 42 --shuffle-cases --output new-pmu-42
python source/experiment2.py --source source --seed 42 --output new-formula-42
python source/remeasure_experiment2.py --source source --output new-paired-42 --seed 42 --cpu 5 --repeats 18
python source/recheck_telemetry.py --source source --output new-telemetry-42 --seed 42 --cpu 5 --sampler-cpu 0
```

重新采集使用新的输出目录。单机复测结果会随温度、调度及频率变化。
