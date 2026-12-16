# 面向上游的 BPE 性能验收

本目录是性能候选的主入口。[交接与进展](../../AGENTS.md)记录当前候选。
[Tokenizers 贡献指南](https://github.com/huggingface/tokenizers/blob/main/CONTRIBUTING.md#claiming-a-performance-improvement)
要求同机 tokbench 前后结果、CPU、系统信息与精确 ID。下面的覆盖范围参考
[已合入的 #2765](https://github.com/huggingface/tokenizers/pull/2765)，双平台及 Qwen 防回退是本项目附加要求。

| 层次 | 每个平台 | 方法 |
|---|---|---|
| 主结果 | GPT-2、Llama 3、DeepSeek-V4 × 6 语料 | 单核 tokbench encode，分模型给出六语料几何平均及逐格结果 |
| 负对照 | BERT-base-uncased、T5-base × 6 语料 | 同上。另列 WordPiece 和 Unigram 波动，不计入 BPE 收益 |
| 长时间运行 | 同 18 个 BPE 组合 × 3 遍 | 每份完整语料约 5 MB，同一 tokenizer 以 10 KiB UTF-8 安全块连续编码。第 1 遍填充缓存，第 2、3 遍观察稳态 |
| 项目防回退 | Qwen2.5 中、英、派生混合 × 512 B、16 KiB、256 KiB | [原九场景](../upstream-nine/README.md)的 P50、P99、四文档 Batch 吞吐。双平台共 54 项，保持原判据 |

六份公开语料为 agentic-swe、chinese、english、japanese、korean、thai。
agentic-swe 含编程任务、终端和工具调用。保留 EPYC 9654、鲲鹏 950 两份独立报告。
这套测试衡量 tokenizer，不代表 vLLM 线上吞吐。

## 判定和统计

- A 为上游基线，B 为候选，C 为与 A 同源独立重编的基线。十轮，每轮三组分别运行，每对先后顺序各五次。每个 tokbench 调用预热后测 5 次。计时单位为 MiB/s，使用驱动原始 mbps 字段。C/A 描述构建与运行合计波动，同源码产物可以字节相同。
- 每个组合报告 A、B 吞吐中位数、同轮 B/A 对数比中位数还原的变化、4,000 次配对 bootstrap 的 95% 区间及 C/A。各模型等权聚合六份语料的速率比。原始数值与逐格损失必须披露。该统计实现是项目选择。
- 标准测试核对 hf-tokenizers、pipeline 的验证标志、ID 哈希和数量。长测每个块在计时外序列化长度及 ID，用 SHA-256 核对各遍、各构建、各轮和平台。脚本不记录原文或原始 ID。缓存占用与淘汰次数需另用插桩版解释，不能从三遍速度反推。
- 正式报告需要两台机器完整数据，并核对九场景使用同一对 tokbench 二进制。缺项、换输入、ID 不符或冒烟数据不能用于验收。异常时丢弃不完整报告，使用新目录复跑。九场景任一项 regression 或 repeat 都会返回 1 并阻止提交。
- 返回 0 只说明证据齐全且防回退通过。人工检查每个模型的收益是否超过重编波动、非 BPE 对照是否稳定、弱项是否能解释。收益不明确、代价未解释或回退未解决时保留实验状态。#2765 没规定统一通过阈值。

## 从仓库复现

Linux、Python 3.10+、Rust 1.100.1、numactl。先准备本地 Cargo 缓存及
[tokbench](https://github.com/huggingface/tokbench) Git 仓库（含 76d9f254）。
按该版本 Makefile 的 models 和 fixtures 规则准备以下公开数据。运行器不下载数据。
使用相同来源和版本，保留文件 SHA-256。两台机器的哈希必须一致。

- DATA/models/{gpt2,llama-3,deepseek-v4,bert-base-uncased,t5-base}/tokenizer.json。
  [模型数据集](https://huggingface.co/datasets/hf-internal-testing/tokenizers-test-data) 中前 3 项用 models/名称/tokenizer.json，后 2 项用根目录的同名 JSON。
- DATA/fixtures/{agentic-swe,chinese,english,japanese,korean,thai}.txt。
  使用 [tokbench-corpora](https://huggingface.co/datasets/huggingface/tokbench-corpora/tree/bafa2fb4795b3bff1ae0c883c9abcb016fdc5964/fixtures)。
  另按[九场景输入说明](../upstream-nine/README.md#inputs)准备 Qwen2.5。缺少数据时禁止用其他模型或重复文本替代。
- 以下命令在项目分支根目录执行。先设置 TOKBENCH、DATA、OUT 为本地绝对路径，OUT 须不存在。设置 CPU、GROUP、NODE 为已检查的空闲单核、同 NUMA 四个物理核和内存节点，CPU 属于 GROUP。HOST 为处理器型号，BUILD 为实际编译器版本、目标、标志和 tokbench 版本，禁止记录私人主机名。

```bash
export BASE=$(git rev-parse c5665e3c^{commit})
export CANDIDATE=$(git rev-parse 88ce0c21^{commit})
export TOKBENCH DATA OUT
M="$PWD/experiments/upstream-matrix"
N="$PWD/experiments/upstream-nine"
bash "$M/build.sh"
arch=$(uname -m)
numactl --physcpubind="$CPU" --membind="$NODE" python3 "$M/run.py" \
  --base "$BASE" --candidate "$CANDIDATE" --host "$HOST" --build "$BUILD" \
  --bins "$OUT" --data "$DATA" --out "$OUT/$arch"
```

build.sh 离线构建，A、B、C 各用独立 target。默认原生目标，交叉构建须显式指定 TARGET、链接器和标志。驱动的旧静态标签不代表实际源码，使用 revision 和哈希核对。新候选必须基于重新核对的上游 main，以上提交仅用于复现本轮。

如需先走通流程，在 run.py 命令中加 --smoke 并换独立输出目录。该模式仅 GPT-2 中英文、1 轮，永不准入。无需服务器即可复查归档和测试：

```bash
cd experiments/upstream-matrix
python3 -B report.py smoke --smoke
python3 -B -m unittest -v
```

每台机器另在新的工作目录跑防回退。这里沿用原脚本生成派生语料及 ID 检查，保留完整日志。下列命令承接上方的绝对路径和环境变量。

```bash
mkdir "$OUT/nine"
cd "$OUT/nine"
ln -s "$DATA" data
for pair in A:base B:cand; do
  arm=${pair%:*}
  name=${pair#*:}-$arch
  ln -s "$OUT/$arm/tokbench" "$name"
  ln -s "$OUT/$arm/ids" "$name-ids"
  ln -s "$OUT/$arm/batch" "$name-batch"
done
numactl --physcpubind="$CPU" --membind="$NODE" python3 "$N/matrix.py" \
  "./base-$arch" "./cand-$arch" "./base-$arch-ids" "./cand-$arch-ids" data latency 10
python3 "$N/noise.py" "$CPU" "$GROUP" "$NODE" calibrated
python3 "$N/batch_repeat.py"
```

把两台的 OUT/架构名 目录放到 RESULTS/架构名，把各自 OUT/nine/calibrated 放到 NINE/架构名。
架构名为 x86_64 和 aarch64。每个主目录保留全部 900 份标准 JSON、meta.json、rows.jsonl 和 complete。
每个九场景目录保留 meta.json、triples.jsonl 和 repeat.jsonl。主报告命令如下：

```bash
python3 -B "$M/report.py" "$RESULTS" --nine "$NINE" > acceptance.md
```

[已归档冒烟运行](smoke/meta.json)使用独立构建的 EPYC 三组程序。完整跨模型矩阵尚未跑完，上一轮仅有 [Qwen 双平台正式报告](../upstream-nine/queue8/batch-trace/README.md)。
