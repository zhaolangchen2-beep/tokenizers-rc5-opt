# 950-204 Tokenizers RC5 性能分析

测试基于 `9839d0fa`、Rust `1.100.1` 和 Python 3.11.6。使用与 9654 相同的 Qwen 模型、五条 524,288-token 中文请求和参考 ID。单核启用了 SVE2 预分词融合与 NFC 快速检查，8 核另启用 BPE 分片。PMU 计数使用已部署的 wheel，调用栈使用同一源码和 release 优化参数重建的 DWARF 版。

采样仅覆盖 tokenizer 测试进程和其线程。绑定 NUMA 节点 2 的候选物理核，以 `SCHED_IDLE` 运行，每个用例受内存和 24 秒时限约束。29 个 CinderX/TMS/WKF 容器的前后快照一致，测试窗口内未观察到相关 OOM、退出或重启事件。

## CPU 热点

下表是用户态周期样本占比。8 核结果合计所有采到的线程，百分比与请求墙钟时间含义不同。

| 符号或内联源码 | 1 核编码 | 8 核编码 | 8 核编码并读取 `ids` |
|---|---:|---:|---:|
| `BPE::merge_word` | 79.86% | 73.13% | 59.14% |
| 其中 `pair_map.rs` | 41.80% | 40.28% | 32.23% |
| 其中 `merge_hot_cold_queue.rs` | 25.05% | 21.67% | 17.56% |
| 其中 `convert.rs` | 6.11% | 5.65% | 4.43% |
| 周期样本数 | 2,651 | 2,423 | 2,932 |

`merge_word+0x2624` 分别占 1 核和 8 核编码周期样本的 20.82% 和 20.39%。这个地址在冷符号对的 MPHF 查表返回 `u64::MAX` 的分支上。旁边是读取槽位键、比较键、按命中结果取值的指令。相邻采样地址经 DWARF 映射到 `MphfMap::get`、`BpeTables::get_value` 和 `Entry::rewrite_neighbours`。周期采样存在 skid，单个指令的样本占比不能直接换算成未命中率或访存延迟。

8 核编码中，分片工作闭包还有 17.75% 的独占样本。这个符号包含内联的 span 处理，不能把整个占比算作 Rayon 调度。当前 Qwen 融合分类闭包独占 2.72%，Normalizer 符号独占 0.87%。

单独采 `Encoding.ids` 时，`PyObject_Malloc`、`PyLong_FromLong` 和 `PyList_SetItem` 分别为 30.03%、14.25% 和 9.10%。其工作负载反复导出已编码对象，包含 Python 对象创建和释放。下方 A/B 则每次重新编码，且输出阶段计时截至结果返回。

## ARM PMU

计数从模型加载、预热和整条 ID 校验结束后开启。每组事件运行比例均为 100%。编码组每个配置处理 20,971,520 个 token。

| 编码配置 | 周期/token | 指令/token | IPC | L1 DTLB refill / 千指令 | DTLB walk / 千指令 |
|---|---:|---:|---:|---:|---:|
| RC5 基线 1 核 | 252.53 | 644.97 | 2.55 | 6.99 | 0.040 |
| 优化版 1 核 | 224.34 | 476.06 | 2.12 | 9.16 | 0.037 |
| 优化版 8 核 | 201.44 | 397.33 | 1.97 | 8.87 | 0.043 |

1 核优化版的周期和指令/token 都下降。8 核的 `L1D cache refill` 约 14.99/千指令，分组内的 `branch-misses` 约 8.21/千指令。L1 DTLB refill 的频率比页表遍历高两个数量级。目前的计数和调用栈支持先验证 BPE 查表路径。要估算页表遍历造成的停顿，还需要能归因的延迟测量。

## 已验证的输出优化

优化版使用 8 核，NumPy 2.4.6。每种输出方式计时 30 次，共 90 次。五条请求的 `int64` DLPack 输出逐 ID 与参考一致。

| 输出方式 | 输出 P50 | 编码及输出 P50 |
|---|---:|---:|
| `encoding.ids` | 4.708 ms | 14.767 ms |
| `np.asarray(encoding.ids, dtype=np.int64)` | 16.403 ms | 26.626 ms |
| `np.from_dlpack(encoding.ids_dlpack)` | 0.174 ms | 10.103 ms |

需要 NumPy `int64` 数组的调用方可直接使用现有 RC5 API。同样生成该数组时，本轮端到端 P50 下降约 62%。这条路径跳过逐 token 创建 Python `int`，Rust 导出端仍有转换成连续 `int64` 数据的成本。

## 建议的优化顺序

1. **BPE 冷 pair 负查询**。每个 worker 分别统计 dense 命中、MPHF 命中和 MPHF 未命中，并按 span 长度拆分。如果反复出现相同的缺失 pair，优先试一个小型线程本地负查询缓存，校验完整 pair key，只收录已确认缺失的键。以完整 token ID 一致、每 token 周期下降为通过条件。
2. **BPE 队列**。统计 `pop` 后因 rank 已变化而丢弃的项，以及每次合并触发的邻居重写次数。按长度与字符类别重新对比 `merge_with_queue` 和 `merge_multipass` 的切换阈值，优先覆盖中文长 span 和混合文本。
3. **查表局部性**。如果负查询缓存收益有限，再 A/B 紧凑的拒绝过滤器或重排冷表布局，观察每 token 周期、L1D refill 和分支未命中。大页优化可等页表遍历被证实是关键路径后再做进程内对照。

## 原始数据

- `profile-sources.tar.gz` 含四份 `perf.data`、叶子抽样、八组计数器 CSV、采集日志、DLPack A/B 原始数据、CinderX 快照和配套 DWARF 库。
- `summary.json` 含归一化 PMU 数字、符号与源码归因、热点偏移及 A/B 汇总。
- `capture204.py`、`compare_output.py`、`summarize204.py` 分别用于采集、输出 A/B 和归因。采集依赖部署目录中的固定样本和 `verify204.py` 保护脚本。
