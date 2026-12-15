# RC5 BPE 冷 pair 查表交接

## 从这里开始

目标是在 204（AArch64）上减少 BPE 冷 pair 查表的编码延迟和 CPU 时间，保持完整 token ID 和 API 返回类型一致。尾延迟也纳入不劣化判断。204 是 CinderX 共用环境，用户要求优先保护原任务。现有实验在 9654 构建，204 仅运行低优先级、绑物理核、限定 NUMA、内存和时长的测试。交接包留给独立分析使用。

- 上游为 Hugging Face Tokenizers `v1.0.0-rc.5`（`1915b16c31697df364a757bfddb6841012e8f4eb`）。
- `source/` 是私仓 RC5 优化线的 `1619e7af118ef9d76e6fc4ca797bcebce13fb56d`，包含 BPE 分片、SVE2 与 AVX-512 后端和 Python `encode(output=...)`。冷 pair 实验基线是这个提交，构建使用 Rust `1.100.1`。归档中有一项 Windows 可移植性调整，`source/tokenizers/LICENSE` 使用与原符号链接目标相同的文本。
- `profile/` 的原始 CPU 采样使用较早的 `9839d0fa`。其 BPE 查表和队列与 `1619e7af` 相同，后者增加了 Python 输出 API。
- `fixtures/sample-inputs.tar.gz` 含 Qwen tokenizer JSON、五条 512K 中文请求、压缩参考 ID、校验所用的脚本。输入包归档 SHA-256 为 `2f3fabc88fe25f25502c60fd8a22b0b533d01c83b41271e7b418485110d06c85`。

## 最先看的源码

| 位置 | 用途 |
|---|---|
| `source/tokenizers/tk-encode/src/models/bpe/tables.rs:263` | 两个内部 ID 都小于 512 时走 dense grid，其余走冷表 |
| `source/tokenizers/tk-encode/src/models/bpe/pair_map.rs:107` | AHash 计算 hash，PtrHash 找槽位，再用完整 64 位 key 确认命中 |
| `source/tokenizers/tk-encode/src/models/bpe/merge_hot_cold_queue.rs:223` | 有效合并后分别重写左右邻居，可能产生两个冷查询 |
| `source/tokenizers/tk-encode/src/models/bpe/convert.rs:118` | 初始相邻 pair 的查表 |
| `source/tokenizers/tk-encode/src/models/bpe/model.rs:176` | 根据 UTF-8 span 字节数选择 queue 或 multipass |

8 核编码 profile 中，`merge_word` 占用户态周期的 73.13%，其中 `pair_map.rs` 为 40.28%，队列相关代码为 21.67%。最热的 `merge_word+0x2624` 在冷表比较失败后的返回分支附近。周期采样有 skid，偏移不是实际 miss 率或访存延迟的直接测量。实际冷表未命中率由单核计数给出，为 75.3%。8 核 DTLB walk 为 0.043 次/千指令。

## 已筛选的候选

- 1,024 槽线程本地负缓存只覆盖 18.4% 的实际冷表未命中，8 核慢 21.6%，单核慢 33.2%。
- 多字节 span 的 8 字节阈值表现稳妥。改 4 或 6 字节没有跨核数收益，16–96 字节整体慢。过期 pop 只占 2.88%，有效合并平均重写 1.88 个邻居。
- 分块双比特过滤重复使用已有的 hash。它提前返回 98.15% 的实际冷表未命中，占全部冷查询的 73.94%。单核配对中位数快 5.63%，8 核测试快 1.77%–4.39%。尾延迟方向跨轮波动，当前是实验候选。
- 同容量单比特只跳过 70.29% 的冷查询，单核慢 4.63%。保留双比特拒绝集合、改为首位提前返回后，单核耗时回到基线水平。相同测试窗口里的普通双比特快 5.98%。
- 双比特单核周期/输出 token 低 4.8%，指令多 8.7%，L2D refill 事件低约 51%。这是两轮全流程计数。双比特只留下 108,369 次原本的冷表未命中，占总冷查询 1.39%。
- 队列路径占 99.05% 的冷查询，含首次构建 pair。建议先计数有效合并中左右邻居都存在且都通过冷表过滤的次数，再决定是否交错执行这两次查询的 hash、pilot 和槽位加载。保持 rank、完整 key 校验与左右入队顺序。

## 可复现材料

1. `experiments/report.md` 是完整的已测结果。对应的 `*-summary.json`、`*.jsonl` 和诊断日志按轮保存。初次做分析可直接读这些文件。
2. `experiments/filter-block.patch` 是可在 `source/` 基线上应用的纯 Rust 双比特过滤候选。`prepare_bpe_experiment.py` 可生成负缓存、阈值、左 token 掩码、分块双比特、同容量单比特和首位提前返回实验。以交接目录为当前目录，用独立源码副本执行 `python3 experiments/prepare_bpe_experiment.py filter-block <source-copy>`。
3. `profile/` 含 1 核和 8 核编码的 `perf.data`、叶子采样文本、编码 PMU 计数、汇总及配套 ARM64 DWARF 符号。没有原采样环境时可直接从叶子文本和汇总分析。用 perf 离线复读时，把 `tokenizers.abi3.so` 放入 symfs 根下录制时的 DSO 相对路径 `tmp/tok-rc5-sve2.Uci20nvR/overlay-symbols/tokenizers/tokenizers.abi3.so`。
4. `wheels/` 含 ARM64 CPython 3.11+ 基线 wheel 和双比特候选。它们使用同样 Rust 版本与依赖锁文件。`experiments/build_bpe_experiment.sh` 记录原构建配置。`bench_pair_queue.py`、`filter_pmu204.py`、`verify204.py` 和 `profile/capture204.py` 记录原计时、PMU 和资源约束。脚本含原环境路径，移植运行需对应调整。
5. 计时和诊断是不同的构建。所有 timed 样本在测量区间外对照完整参考 ID，比较时同时记录墙钟、进程 CPU 和 P95。

建议并行审阅时分别关注过滤器热路径指令与查表布局，以及邻居更新的依赖链。输出可包含具体源码范围、收益假设、验证用例和潜在回归，方便做独立 A/B。
