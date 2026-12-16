# Tokenizers 优化项目接手入口

当前项目分支为 `codex/rc5-optimizations`。开始前看 `git status -sb`，保留现有改动。默认用中文说明结果，写明基线、模型、负载、CPU、指标和未验证项。

## 当前目标

首要目标是把有效的 BPE 优化或可复现测试贡献到 huggingface/tokenizers。面向推理服务关注单请求延迟、并发吞吐和资源预算。通用优化在 Arm 和 x86 上都保留。不能靠关闭对手有效路径来证明硬件优势。上游性能补丁在最新上游 main 上独立验证，遵循[贡献说明](https://github.com/huggingface/tokenizers/blob/main/CONTRIBUTING.md#claiming-a-performance-improvement)。

RC5 固定版本的长中文优化另行维护，见[历史交接](HANDOVER.md)和[48 核结果](experiments/rc5-48/README.md)。当时 512K 中文 P50 鲲鹏 0.594825 ms、EPYC 0.597542 ms 的比较明确移除了 EPYC SSSE3，保留 SSSE3 的历史值为 0.524392 ms。不要用这组数字代表当前上游或 vLLM 性能。完整词片分片能保证 BPE 边界，不能假定线上每条请求独占 48 核。

## 当前候选与状态

- 上游快照 `c5665e3c`，候选分支 `codex/upstream-queue8`，最近一次正式测试为 `88ce0c21`。候选分支只含源码与 Rust 测试。项目分支保留工具、报告及[相对上游的完整补丁](experiments/upstream-nine/queue8/batch-trace/isolate.patch)。不要将 RC5 项目分支整体提给上游。
- 进展依次为[内联八槽](experiments/upstream-nine/queue8/calibrated/README.md)、[复用 Vec](experiments/upstream-nine/queue8/reuse/README.md)、[隔离长词片路径](experiments/upstream-nine/queue8/batch-trace/README.md)。当前实现在 hot 向量不超过 8 个元素时只维护最小键，超过阈值切回堆。修改点是 tk-encode 下 models/bpe 的 merge_hot_cold_queue.rs 和 model.rs。
- **状态 HOLD，未提交上游。** 既有 Qwen2.5 双平台 54 项通过 53 项。EPYC 英文 16 KiB 四文档 Batch 吞吐 −1.242%，噪声界限 0.399%，95% 区间 [−1.864%, −0.759%]。鲲鹏各项在噪声内，但短英文噪声较大。ID 一致，Rust 单测 249 通过、1 忽略。正式吞吐数据、其余场景和运行条件见上一条最后的报告。
- 英文约 94% 词片直接命中词表，约 0.039% 进入队列，见[路径计数](experiments/upstream-nine/queue8/diagnosis/README.md)。同一二进制内部切换队列时六项英文区间均跨零，插桩后中档结论也反转。代码布局和调度都是待验证假设。不要重复把单独禁内联、占位或简单缩减容量当作已验证修复。

## 下一步及验收

1. 从[验收矩阵](experiments/upstream-matrix/README.md)开始。参考 #2765 的 3 个 BPE 模型和 2 个负对照 × 6 语料、10 轮、独立重编基线、BPE 三遍长测。两台均需正式数据。仅有 9654 上 GPT-2 中文和英文的真实冒烟验证，完整矩阵待跑。已有实验机缺 Llama 3、DeepSeek-V4、BERT、T5 及四份语料，Arm 还缺 GPT-2。新环境先检查本地资产。
2. 继续定位 EPYC 英文 16 KiB 回退，优先控制重编、链接布局和前端停顿，固定同机同核、相同负载，记录反例。八槽与原堆的选择只放进诊断版本。新候选先做 Rust 正确性测试，再跑完整主矩阵和[九场景防回退](experiments/upstream-nine/README.md)。不以平均收益抵消单格回退，保留所有复测结果。
3. 使用 `git diff c5665e3c 88ce0c21` 检视现有候选。若克隆时只取了项目分支，先拉取候选分支及其历史。复现历史数据时固定提交；新工作先核对上游最新 main，基线变化时全量重测。更新本文件中的状态和证据链接，便于下一位接手。
4. 真实 vLLM 并发、TTFT 和服务 CPU 预算仍待测。现有原生 Rust Batch 不能代替服务指标。使用共享服务器前确认空闲 CPU、NUMA 和其他任务，保护 CinderX 等现有业务，不更改全局设置。服务器入口、密钥和私有路径由使用者环境提供。不要将其写入仓库。

在项目分支根目录离线复查（Python 3.10+）：

```bash
python -B experiments/upstream-matrix/report.py experiments/upstream-matrix/smoke --smoke
python -B -m unittest discover -s experiments/upstream-matrix
python -B experiments/upstream-nine/queue8/batch-trace/check.py
```

最后一条应先报告 ID cross-check passed，随后以状态 1 退出，表示已知性能阻塞。出现异常或缺少数据需另行排查。
