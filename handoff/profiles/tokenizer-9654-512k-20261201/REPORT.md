# EPYC 9654 单核 Tokenizer CPU Profile

在 `9654-63` 上，优化后的 512K 中文请求主要耗在 **BPE 合并（63.67%）** 和 **Python `.ids` 列表输出（19.02%）**。算上词片哈希、动态缓存和静态词表查找，BPE 相关路径占整个 tokenizer 采样 CPU 时间的 **74.69%**。

## 测量场景

- `9654-63`，AMD EPYC 9654，固定逻辑 CPU `80`，采样前 CPU `80` 和 SMT 同胞 `272` 均为 100% idle。Python `3.11.6`，HF Tokenizers `1.0.0rc3`，Qwen2.5 词表。
- AVX-512 预分词融合与 NFC 快速检查均开启，默认词片缓存，`add_special_tokens=False`，输出为 Python `.ids` 列表。每组新建 tokenizer，预热短文本后依次编码 5 条不同的中文问答，组内保留缓存。共 24 组、120 次请求，每次 524,288 个 token ID 全量校验通过。
- 采样窗口覆盖已渲染 prompt 的 `Tokenizer.encode()` 到 `.ids` 返回。模型与语料加载、短文本预热、逐 ID 校验及结果释放都在窗口外。`950-204` 未参与本次运行。

## 各阶段 CPU 占比

| 阶段 | 样本数 | 占比 | 估算 CPU ms / 请求 |
|---|---:|---:|---:|
| 特殊及追加 token 匹配 | 0 | 0.00%¹ | — |
| NFC 归一化 | 22 | 0.40% | 0.18 |
| 预分词与边界生成 | 149 | 2.68% | 1.24 |
| 词片哈希及动态缓存读写 | 435 | 7.84% | 3.63 |
| 静态词表快捷查找 | 177 | 3.19% | 1.48 |
| **BPE 合并** | **3,535** | **63.67%** | **29.46** |
| 原生 ID 写入、缓冲区与后处理 | 116 | 2.09% | 0.97 |
| 其他原生开销及未细分样本 | 62 | 1.12% | 0.52 |
| **Python `.ids` 列表输出** | **1,056** | **19.02%** | **8.80** |
| 合计 | **5,552** | **100%** | **46.27** |

¹ 特殊 token 匹配符号没有命中独立样本。0.00% 表示本轮的归因结果，真实开销在当前采样粒度下无法单独估计。

占比用 `task-clock` 的采样周期求和。每个样本代表 1 ms 的目标任务 CPU 时间，包含用户态和内核态。原始文件有 5,559 个样本，7 个落在目标时间窗口外，记录统计未出现 `LOST` 事件。表中各行独立四舍五入。采集期间记录到的墙钟 P50 为 **45.96 ms**，其中 `encode()` 为 **37.12 ms**，`.ids` 为 **8.67 ms**，三列独立取区组中位数。

## 热点解释

**BPE 合并。** `PipelineBPE::merge_word` 占原生 `encode()` 样本的 78.63%。函数内的 `+0x1fa2` 有 830 个样本，占全流程约 14.95%。反汇编显示这一位置是查表读键并比较后紧接的条件跳转，支持把邻居合并优先级查询作为热点继续分析。确定缓存层级、访存延迟或分支误判贡献需要单独的 PMU 事件。

**词片缓存与静态词表。** 在 `encode_sequence_with` 内联区域，`+0x5ec` 附近属于动态缓存槽位探测，`+0x7a0` 附近属于静态词表读键校验，两处分别命中 302 和 157 个样本。合并后的内部符号到词表 ID 的映射和输出复制归入原生写入。其余无法从符号及指令边界确认的样本留在原生未细分项。

**Python 输出。** `.ids` 通过单独的时间戳边界归因。典型热点有 `PyObject_Malloc`（246 个样本）、`PyList_SetItem`（89 个）和 `PyLong_FromLong`（65 个）。`.ids` 的 1,056 个样本中，有 539 个样本的叶帧位于内核，`exc_page_fault` 和 `clear_page_erms` 较突出，反映大量 Python 对象和列表分配触及新内存页时的开销。

## 原始文件与复算

- [perf.data](perf.data) 是原始 `perf record` 文件。[perf-script.txt.gz](perf-script.txt.gz) 保留时间戳、采样周期和调用栈。[windows.jsonl](windows.jsonl) 保留每条请求的边界。
- [tokenizers.abi3.so](tokenizers.abi3.so) 是采集时的 ELF。[buildids.txt](buildids.txt)、符号表和 [perf 事件统计](perf-statistics.txt) 可用于核对。原始记录的 SHA-256 为 `d98bca012ef93934870792c6527b3367ace0c01463475661c23cb458612075f9`。
- [stages.csv](stages.csv) 是阶段数据，[analysis.json](analysis.json) 包含汇总和各阶段叶符号。[capture.sh](capture.sh)、[profile_tokenizer.py](profile_tokenizer.py) 和 [analyze_profile.py](analyze_profile.py) 是采集与归因脚本。

在交付目录可直接运行 `python analyze_profile.py .` 重算表格。在采集机可用 `perf report --stdio -i perf.data` 查看原始记录。其他机器可直接读取符号化调用栈或用随附 ELF 核对 tokenizer 地址。

重新采集时，在采集机上把脚本放在同一目录，执行下列命令。

```bash
work=/home/tokenizer-opt-512k.MeGiVuXZ
out=$(mktemp -d "$work/runs/profile.XXXXXXXX")
bash capture.sh "$work" "$out" 24 80
python3.11 analyze_profile.py "$out"
```
