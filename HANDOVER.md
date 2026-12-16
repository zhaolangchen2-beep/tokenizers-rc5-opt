# Tokenizers RC5 长文本性能优化交接手册

向上游提交性能优化前，按[性能 PR 验收标准](experiments/upstream-nine/README.md#performance-pr-acceptance)核对上游要求与双平台九场景噪声测试。参见[八槽队列验收结果](experiments/upstream-nine/queue8/calibrated/README.md)。

最新的 [48 核中文 512K 验收与优化表](experiments/rc5-48/README.md) 包含独立构建补丁、复测脚本和双平台数据。实验版需 CPython 3.11，默认包未切换 ABI。

## 1. 项目概览

目标是降低 Qwen2.5-7B 单条长中文请求的 CPU 编码延迟，同时保持 token ID、顺序和原有 API 语义。另一项工作是比较 AArch64 与 x86-64 的执行效率，为上游提供可复现的测试和独立补丁。

最重要的发现是单条长文本未必能用满线程池。完整词片并行带来了最大的一步改善。进一步把前处理移入各分片还可缩短关键路径，但需要额外证明切点安全。

**阅读顺序**　先看第 2 节确认版本，再看第 5 节前七步了解本分支。第 6–7 节给出公开测试和构建方法，第 8–10 节记录分析、负结果及后续工作。

## 2. 版本与复现边界

| 版本 | 用途 |
|---|---|
| [原始 RC5](https://github.com/huggingface/tokenizers/commit/1915b16c31697df364a757bfddb6841012e8f4eb) | 串行语义与性能基线 |
| 本分支代码快照 `5a24e535` | 包含完整词片分片、融合预分词、NFC 快检、冷表过滤与哈希、单元素热队列和 Python 输出选择 |
| [上游 main 测试快照](https://github.com/huggingface/tokenizers/commit/5bd5a4299a1da933ea37afd3920e2d987b842ad9) | 对照固定到该提交，新版本需要重测 |
| 实验组合 | 另含 Qwen 标点早切、分片参数、线程放置、小词缓存和队列初始化等。部分平台使用不同布局。未随本分支完整发布 |

下文的 **4–5 ms 属于实验组合**。本分支的历史累计结果见第 5 节。原始输入、逐请求日志和实验构建不在仓库内。公开示例可验证流程和正确性，不承诺复现相同绝对延迟。

项目提交顺序为 `eb2b3887` 固定工具链 → `265a6893` 长输入优化 → `9839d0fa` SVE2 → `1619e7af` Python 输出 → `6706ca5a` 分片、冷查询、热队列 → `cc2e90f7` 恢复普通堆 → `5a24e535` 重新启用单元素热队列。曾经撤出的紧凑条目和小缓存只恢复到实验配置。

## 3. 同轮对照

五条中文请求，每条恰好输出 524,288 个 token。两端各分配 8 个物理核、16 个逻辑线程。上游使用默认指令分派。

| 配置 | 9654 P50 / P95，ms | Arm P50 / P95，ms | CPU 时间 / 墙钟中位数，9654 / Arm |
|---|---:|---:|---:|
| RC5 stock | 46.328 / 52.546 | 51.974 / 55.379 | 1.00 / 1.00 |
| 上游 main，线程上限 1 | 45.234 / 49.771 | 51.966 / 55.800 | 1.00 / 1.00 |
| 上游 main，线程上限 16 | 45.323 / 50.275 | 52.025 / 55.621 | 1.00 / 1.00 |
| RC5 优化实验组合，16 worker | **4.061 / 4.376** | **4.991 / 5.479** | **12.35 / 12.12** |

同机上游 16 线程上限的耗时分别是组合版的 **11.16 倍、10.42 倍**。这是整套配置差异，包括算法、实现、线程放置等。不能把全部收益归到某一条指令。上游已有 Qwen BitCannon、NFC 快检、词缓存、批量及特殊片段并行。当前五条请求没有产生足够可并行任务。CPU/墙钟接近 1 支持这个解释，不能据此推出 batch 也不能并行。该比值包括等待时消耗的 CPU，不能当作精确有效核数。

### 计时契约

- 固定五条不同的中文请求，工作负载名 `zh-doc-512k`。512K 指每条输出 524,288 个 token，和字节数、字数无直接等价关系。
- 每轮随机交错四种配置，每配置启动新进程，加载和编译一次，按本轮相同顺序预热前两条，再测五条。12 轮 × 5 条 = 每主机每配置 60 次。预热后进程内保留缓存，和连续无限热跑有区别。
- 用 `perf_counter_ns()` 只包围 `compiled.encode(prompt, add_special_tokens=False)` 返回 Encoding。加载、编译、预热、读取 `.ids`、构造数组、哈希、校验及释放均排除。下游若实际要列表，应另测到列表返回。
- 在计时外将完整输出逐 ID 对照固定参考。任何不一致均让该组失效。
- P50 取全部样本中位数，P95 用线性插值，位置为 `(n−1)×0.95`。自提升 = (旧 P50 − 新 P50) / 旧 P50。配对改善取同轮同输入比值后统计，不能与 P50 之比混用。报告中的 latency change 为负时代表更快，吞吐量则相反。
- 12 轮适合定位大差距。小于几个百分点的变化需独立复测，按轮次重采样并报告区间。60 个样本的 P95 只由很少的尾部样本决定。不能凭一次点值宣称无回退。

## 4. 数据流与每个优化点

```text
已渲染的 UTF-8 文本
  → 识别特殊 token，保护不可拆区域
  → 可选 Qwen 早切，符合规则才在中文标点前分片
  → NFC 规范化或确认可直通 → Qwen 预分词，得到词片边界
  → 通用 BPE 分片可在完整词片之间分工
  → 对每个词片查词缓存，未命中时构造初始符号
  → 短片 multipass / 长片候选队列，反复合并优先级最高的相邻符号
       查 pair → 高频密集表，或冷表过滤 → 可能命中才精确查表
       合并后只更新受影响的左右邻居，跳过失效候选
  → 按输入次序拼接 → Encoding → 可选 Python list / NumPy 等
```

早切和完整词片分片是两个可选入口。早切成功时分片内部已经执行前处理与编码，无需再嵌套启动一轮并行。分支入口见 [pipeline](tokenizers/tk-encode/src/tokenizer/pipeline/mod.rs) 和 [并行调度](tokenizers/tk-encode/src/tokenizer/pipeline/parallel.rs)。

### 4.1 并行化和正确性

- **通用分片**。BPE 合并不能跨预分词边界。先拿到完整词片，再按累计字节量分组，按原顺序收集结果。分支门槛为正文至少 256 KiB、至少 8,192 个 span、多线程且能切出至少两片。目标 48 KiB，分片上限为线程数的 4 倍。单个超长词片无法直接从中间切。安全切分也可能因工作不均而没有收益。
- **Qwen 早切（未发布实验）**。原方案中预分词仍是串行部分。实验提前在基本汉字后、句号/顿号/全角逗号前寻找边界，将标点留给右片。只接受已识别的 Qwen 单数字、Isolated、非反转规则，检查规范化和新增词条件。目标后约 1 KiB 内找不到合适切点就跳过，实际片数不足时退回原路径。早期原型按 48 KiB、线程数 × 3 限制，实验构建另有 32 KiB、上限 48 片的参数。切点必须与完整串行语义等价，不能机械等分 UTF-8 字节。
- **线程放置**。8 个物理核配 16 个逻辑线程。Arm 先放每核的第一线程再放 SMT 同胞，9654 在固定 CPU 集合内由系统调度。NUMA 内分配，减少跨节点访问。固定放置会影响结果，不能算作纯算法增益。

### 4.2 SIMD、BPE 与输出

| 功能 | 机制和边界 | 代码入口 |
|---|---|---|
| Qwen 融合预分词 | 一次块扫描生成所需字符分类和边界信息，减少中间数组读写。x86 AVX-512，Arm SVE2。特殊字符和块尾要保留原规则 | [qwen_fused.rs](tokenizers/bitcannon/src/models/qwen_fused.rs) · [Arm](tokenizers/bitcannon/src/models/qwen_sve2.rs) · [x86](tokenizers/bitcannon/src/models/qwen_avx512.rs) |
| NFC 快检 | 常见已经规范化的文本可直接通过，无法证明安全时交还完整 Unicode 处理。不能简单跳过所有中文规范化 | [nfc_simd.rs](tokenizers/tk-encode/src/normalizers/nfc_simd.rs) |
| 词缓存 | 每个 worker 保存近期整词片编码，命中省去后续合并。容量小可减少工作集，也可能在高复用语料中引发淘汰 | [BPE 模型](tokenizers/tk-encode/src/models/bpe/model.rs) |
| 冷 pair 过滤 | 两个 token ID 拼成 64 位键。高频区域直查，冷区先检查同一块内的两位，缺任一位可确定无规则。Arm 用 CRC32C 定位过滤位，误报需继续查表 | [查询路由](tokenizers/tk-encode/src/models/bpe/tables.rs) · [过滤和哈希](tokenizers/tk-encode/src/models/bpe/pair_map.rs) |
| 精确查询 | splitmix64 置换整数键，PtrHash 负责定位候选槽，核对完整键后读取合并优先级和新 ID。完美哈希仅保证集合内定位，不能省略成员验证 | [pair_map.rs](tokenizers/tk-encode/src/models/bpe/pair_map.rs) |
| 合并队列 | 初始候选按优先级排序，动态邻居候选进热队列。只有一个热候选时避免一般堆操作。紧凑索引和初始化排序另属实验，需验证超长输入回退 | [队列](tokenizers/tk-encode/src/models/bpe/merge_hot_cold_queue.rs) · [初始转换](tokenizers/tk-encode/src/models/bpe/convert.rs) |
| Python 返回形式 | 默认 Encoding，调用者可显式选 output="list" 或 "numpy"。DLPack 用于数组互操作，不保证所有类型转换都零拷贝。不得把省去列表转换算成 BPE 加速 | [compiled.rs](bindings/python/src/compiled.rs) · [接口测试](bindings/python/tests/test_encode_output.py) |

### 4.3 Python 调用栈与输出成本

Python 调用 [CompiledTokenizer.encode](bindings/python/src/compiled.rs)，PyO3 使用 `py.detach` 在 Rust 编码期间释放 GIL。返回 [Encoding](bindings/python/src/encoding.rs) 后读取 `.ids` 才会把结果转成 Python 整数列表。这个阶段包含原生绑定和 CPython 对象分配，不能当作 Python 字节码执行时间。

早期 Arm RC5 八核实验中，列表输出 P50 为 4.708 ms，编码加列表为 14.767 ms。两项中位数之比约 31.9%。若下游接受 NumPy int64，使用 `np.from_dlpack(encoding.ids_dlpack)` 时输出为 0.174 ms，编码加输出为 10.103 ms。这两种输出类型不同。第 3 节没有计入列表构造，也未单独测解释器占比。

## 5. 逐步优化账本

前七项来自同一个累计矩阵。后续均为独立实验，仅比较相邻的同轮数据。正百分比表示延迟下降，不能直接相加。CRC 行中 x86 使用回退路径。

| 类别 | 优化项 | 9654 P50 与改善率 | Arm P50 与改善率 | 纳入状态 |
|---|---|---:|---:|---|
| BPE 分片并行 | 按完整预分词片并行 BPE，保持原顺序 | 46.47 → 15.74 ms (+66.12%) | 51.88 → 18.95 ms (+63.47%) | 已进分支 |
| BPE 分片并行 | 细分片与 SMT | 15.74 → 14.13 ms (+10.24%) | 18.95 → 17.09 ms (+9.83%) | 已进分支，实测此步由 8 改为 16 线程 |
| SIMD 前处理 | Qwen 融合预分词与 NFC 快检，AVX-512 / SVE2 | 14.13 → 6.85 ms (+51.50%) | 17.09 → 9.08 ms (+46.84%) | 已进分支 |
| BPE 冷表 | 分块双比特拒绝过滤 | 6.85 → 6.57 ms (+4.08%) | 9.08 → 8.67 ms (+4.53%) | 已进分支 |
| BPE 冷表 | `splitmix64` 替换 AHash | 6.57 → 6.56 ms (+0.14%) | 8.67 → 8.34 ms (+3.86%) | 已进分支 |
| BPE 冷表 | Arm CRC32C 加速拒绝过滤 | 6.56 → 6.58 ms (-0.30%) | 8.34 → 8.19 ms (+1.82%) | 已进分支，9654 为同轮 x86 对照 |
| BPE 队列优化 | 单元素热队列 | 6.58 → 6.49 ms (+1.44%) | 8.19 → 8.16 ms (+0.36%) | 已恢复到分支 |
| BPE 分片并行 | 在安全边界先切片，片内并行做前处理和 BPE | 6.58 → 5.38 ms (+18.25%) | 8.10 → 6.36 ms (+21.50%) | 仅实验 |
| BPE 分片并行 | 目标约 32 KiB，Arm 本地 NUMA 并逐 worker 绑定 | 5.37 → 4.62 ms (+13.83%) | 6.30 → 5.37 ms (+14.72%) | 保留当前实验配置 |
| BPE 队列优化 | 20 字节条目，16 位邻居索引 | 4.63 → 4.57 ms (+1.23%) | 5.43 → 5.42 ms (+0.17%) | 已恢复到 9654 实验组合 |
| BPE 冷表 | NEON `SHRN` 标签掩码 | 4.57 ms（原生掩码对照，改善率不适用） | 5.46 → 5.39 ms (+1.34%) | Arm 实验候选，独立复测配对快 2.06% |
| BPE 冷表 | 每 worker 缓存 64K → 8K 槽位 | 4.56 → 4.23 ms (+7.29%) | 5.42 → 5.27 ms (+2.79%) | 双平台缩容对照，中间档位 |
| BPE 冷表 | 每 worker 缓存 8K → 1K 槽位 | 4.32 → 4.12 ms (+4.68%) | 5.13 → 5.04 ms (+1.77%) | 双平台实验组合启用 1K |
| BPE 队列优化 | 预留空间直接写入与 3–4 项 SIMD 冷排序组合 | 4.13 → 4.03 ms (+2.34%) | 5.05 → 4.94 ms (+2.09%) | 保留实验候选 |

固定队列、16 线程和放置的 Arm 缓存专项对照中，每档 60 次，64K、8K、1K 的 P50 分别为 5.306、5.132、4.949 ms，P95 为 5.825、5.632、5.469 ms。64K → 1K 的 P50 降 6.72%。词片复用率、模型及并发变化都可能改变最优容量。

## 6. 运行对照测试

使用 Python 3.11，先按第 7 节分别构建原版和本分支 wheel。在独立环境中使用同一份 [Qwen2.5-7B tokenizer.json](https://huggingface.co/Qwen/Qwen2.5-7B/resolve/d149729398750b98c0af14eb82c78cfe92750796/tokenizer.json)。可从[公开中文语料](https://huggingface.co/datasets/huggingface/tokbench-corpora/resolve/bafa2fb4795b3bff1ae0c883c9abcb016fdc5964/fixtures/chinese.txt)准备五个不同的 UTF-8 文本文件。

**样本准备**　用原版逐条编码并调整每条文本的结尾，直到各自恰好产生 524,288 个 ID。截取字节数或直接截断输出都会改变测试含义。记录模型和输入哈希。若只做功能检查，可在独立测试中改用较小的目标长度，并标注实际规模。

将下列示例另存为 `bench.py`。它在原版环境生成参考，候选进程只读参考。仅在小端、unsigned int 为 4 字节的平台间交换这些参考文件。

```python
from array import array
from hashlib import sha256
from pathlib import Path
import random
import sys
from time import perf_counter_ns
from tokenizers import Tokenizer

mode, block, model, *files = sys.argv[1:]
if mode not in {"reference", "measure"} or len(files) != 5:
    raise SystemExit("bench.py reference|measure ROUND tokenizer.json file1 ... file5")
if sys.byteorder != "little" or array("I").itemsize != 4:
    raise RuntimeError("expected little-endian uint32")
texts = [Path(f).read_text(encoding="utf-8") for f in files]
if len(set(texts)) != 5:
    raise ValueError("expected five different texts")
tok = Tokenizer.from_file(model).compile()
random.Random(59183 + int(block)).shuffle(texts)
for text in texts[:2]:
    tok.encode(text, add_special_tokens=False)
for text in texts:
    key = sha256(text.encode()).hexdigest()
    ref = Path(key + ".ids")
    start = perf_counter_ns()
    result = tok.encode(text, add_special_tokens=False)
    ns = perf_counter_ns() - start
    ids = array("I", result.ids)
    if len(ids) != 524288:
        raise ValueError((key, len(ids)))
    if mode == "reference":
        with ref.open("xb") as stream:
            stream.write(ids.tobytes())
    elif ids.tobytes() != ref.read_bytes():
        raise ValueError("ID mismatch " + key)
    print(block, key, ns, flush=True)
    del result, ids
```

在同一个数据目录下运行。假定两个虚拟环境分别为 stock 和 candidate，文本文件名为 1.txt 至 5.txt。先生成一次参考，再交错启动独立进程。下例使用 Bash，在空的结果目录中运行。

```bash
set -euo pipefail
files=(1.txt 2.txt 3.txt 4.txt 5.txt)
stock/bin/python bench.py reference 0 tokenizer.json "${files[@]}"
for round in {0..11}; do
  order=(stock candidate)
  if (( round % 2 )); then order=(candidate stock); fi
  for build in "${order[@]}"; do
    enabled=0
    if [[ "$build" == candidate ]]; then enabled=1; fi
    HF_PAR_BPE=$enabled HF_FUSED_SIMD=$enabled HF_NFC_SIMD=$enabled \
      "$build/bin/python" bench.py measure "$round" tokenizer.json "${files[@]}" >> "$build.tsv"
  done
done
```

每行以空格分隔轮次、输入摘要和纳秒数。统计前确认两组各有 60 个唯一的轮次与输入组合。两端采用相同物理核预算，按本机拓扑设置 CPU 亲和性与本地 NUMA 分配。先验证环境空闲，记录实际线程数、调度策略和 CPU 时间。不要在共享主机上抢占已有负载。

这组命令比较两个 wheel。要隔离单项开销，应在同构建中仅改一个有效开关或分别构建候选补丁。冷表和队列改动不由以上三个变量控制。每次修改开关后要启动新进程。需要列表的业务另计 `.ids`，并单独报告短文本、批处理和多请求并发。

## 7. 构建与最小验证

历史测试使用 Rust 1.100.1、Python 3.11 与锁定依赖。分别在两个独立源码根目录中运行以下命令。先安装 maturin，确保使用匹配的 Rust 工具链。每个变体使用独立的 Cargo 目标目录和 wheel 输出目录。

```bash
set -euo pipefail
export CARGO_TARGET_DIR="$PWD/target-bench"
mkdir -p wheels
(
  cd bindings/python
  python3.11 -m maturin build --release --locked -j 2 --out ../../wheels
)
sha256sum wheels/*.whl
```

在数据目录用 `python3.11 -m venv stock` 和 `python3.11 -m venv candidate` 创建环境，再分别通过对应环境的 `python -m pip install` 安装唯一匹配的 wheel。检查 `python -c 'from tokenizers import tokenizers; print(tokenizers.__file__)'` 指向预期库。

**验证梯度**

1. 源码树内先用 `git diff --check` 和相关单测。BPE 在 Rust workspace 中可用 `cargo test --locked -p tk-encode --features bpe,normalizers,parallelism,fancy-regex --lib bpe`。Python 输出变更在已加载候选 wheel 的环境跑 `python3.11 -m pytest bindings/python/tests/test_encode_output.py -q`。检查 Python 实际导入位置。
2. SIMD 改动覆盖 Qwen 分类与边界、NFC 快检、非基本区、组合字符、混合数字、emoji、UTF-8 块尾和标量回退。Unicode 分类失败先锁定编译器和依赖版本，不能直接改预期放行。
3. 分片改动覆盖空串、阈值前后、单个超长词片、无标点长串、新增词、特殊 token、offset、padding、truncation、顺序与线程数 1/8/16。固定五条 ID 全过只证明该语料，不足以证明通用正确性。
4. 同轮 A/B 控制变量。版本间分别记录 git SHA、dirty patch、工具链、Cargo.lock、特性、ELF、CPU/NUMA、实际线程、输入摘要和测试起止时间。独立复测长中文、短 ASCII、中英混排和 batch，诊断版与计时版分开。

## 8. 硬件与热点

### 8.1 测试平台

两端均为双路，每路 96 个物理核、每核两个逻辑线程。比较时采用单 NUMA 节点内的 8 个物理核和 16 个线程。

| 项目 | EPYC 9654 | Kunpeng 950 |
|---|---|---|
| CPU | AMD EPYC 9654 | HiSilicon Kunpeng 950 7592C |
| 整机 | 双路，每路 96 核，每核双线程，8 NUMA | 双路，每路 96 核，每核双线程，4 NUMA |
| 每核 L1D / L1I / L2 | 32 / 32 KiB / 1 MiB | 64 / 128 KiB / 1 MiB |
| 测试 8 核共享 L3 | 32 MiB | 22.75 MiB |
| 上游 Qwen 分类 / 项目优化 | AVX-512 VBMI / AVX-512 | NEON / SVE2 |
| 热测有效频率、用户周期/token | 3.73 GHz、339.04 | 2.57 GHz、275.53 |
| 热测平均用户态并行度 | 13.23 | 13.84 |

Arm 的用户周期/token 更少，但有效频率也更低。周期是线程累计，不能直接把墙钟乘主频当作所有线程的总周期。频率来自热测用户周期与 CPU 秒之比，未做等频实验，不能说差距全由频率造成。L1 更大也不意味着所有查表都更快，访问依赖、冲突、复用距离和共享 L3 都有影响。

### 8.2 先分清耗时口径

专门的阶段插桩测得 9654 / Arm 单次均值 3.830 / 4.338 ms，差 0.508 ms。并行工作窗口 3.171 / 3.633 ms，解释约 91% 的墙钟差。输出拼接 0.089 / 0.125 ms。各分片累计 NFC 为 0.228 / 0.569 ms，Qwen 预分词 1.967 / 2.725 ms，BPE 45.889 / 52.133 ms。BPE 占这三项累计差额约 85%。**并发发生的分片耗时不能直接相加成单请求墙钟。**

早期 Arm 八核 RC5 采样中，队列相关路径占用户周期的 67.65%，其中邻居更新占总周期 37.96%，队列本体 18.12%，初始转换 11.57%。multipass 仅占 0.59%。该构建早于第 3 节的组合，后续需要重新定位。

重新定位时先留一份无插桩时延，再用匹配构建的符号、build ID、源码及 perf.data。Linux 下可用 `perf report --stdio -i perf.data` 看调用栈，`perf script --inline -i perf.data` 展开内联。函数偏移如 merge_word+0x1fa2 只对匹配的 ELF 有意义。缺少符号先找配套构建，不能直接查另一版本同名函数。采集时分离预热、ID 校验和 I/O，按同一输入量归一化 cycles/token、分支错误、L1D refill、dTLB miss，记录事件是否支持及复用比例。profile 的周期占比不能直接当作可获得的墙钟收益。

## 9. 已做尝试和下一步

| 方向 | 数据与判断 |
|---|---|
| 负查询缓存 | 冷 pair 统计中 75.3% 冷查询未命中，其中 88.2% 曾出现，但直接映射 1K 负缓存只能覆盖 18.4% 未命中。全局重复多不等于短期局部性好 |
| 热层、角色位、替代表 | 五项验证中，warm 表叠加过滤后 8 核慢 2.09%，角色位慢 2.83%，商值缓存行表慢 21.10%。保留双比特过滤和完整键验证 |
| 冷表预取与向量桶 | 四对一批过滤后预取，两端 P50 分别慢约 11% / 12.5%。左右邻居成对查、键值合读、分离标签桶未带来稳定收益。 |
| 更大 L1 的利用 | 16 KiB 词片热层、密集索引分块、按 rank 排序均未稳定受益。拒绝过滤器从 256 KiB 缩到 64 KiB，两端 P50 回退 6.32% / 5.43%。不要只为了放进 L1 缩小结构 |
| 队列和短片 | 32 字节对齐叠加 NEON 后独立增量不确定。预取 4 项未确认。ASCII multipass 复用在早期短 ASCII 单核配对快 19.53%，512K 累计矩阵却为 −0.47% / +0.05%，明确未纳入。 |
| 调度 | 已扫 32、48、64、80、96 片、并行拼接、8/12/16 worker、轮转、原子领片等。Arm 原子领片独立复测仅约 0.04%。 |
| 按长度跳缓存 | ≥17 字节词片在 Arm 命中率仅约 0.28%，复测长请求配对改善区间仍跨零，短 ASCII P50 上升。不能据此设全局阈值。 |
| 汉字内部再切 | Han 安全切分仅移出原队列字节 0.37%，队列片段还多 2,000 个，9654 单核持平、P95 点值变差。与标点前早切属于不同阶段 |

后续优先测量最后完成的分片，记录过期候选、邻居重查、分支错误和访存事件。按词片长度比较两端，先定位差距再调整布局。通用优化应同时应用于两种架构，保留各自原生指令分派。

## 10. 上游贡献方向

- **长请求并行**。先提交公开语料的普通长段、多特殊段和无安全切点测试。记录实际任务数、CPU/墙钟和串行等价，再讨论完整词片并行与 Qwen 早切。
- **整数预哈希**。独立验证 splitmix64，保留完整键确认。标准吞吐与长请求延迟可能方向不同，不能承诺普遍加速。
- **缓存配置**。测试快照中 [tokbench 适配器](https://github.com/huggingface/tokbench/blob/76d9f254678d52fb7bd8765b7a3af9eb4b91699e/engines/pipeline/src/lib.rs) 写入的 model.cache_capacity 未被 [BPE 加载器](https://github.com/huggingface/tokenizers/blob/5bd5a4299a1da933ea37afd3920e2d987b842ad9/tokenizers/tk-serialize/src/from_json/model.rs) 应用。应在计时前读回有效容量，避免把相同配置作为多组对照。
- **SIMD 与 Python 输出**。先验证通用回退和不同输入类型的正确性，再评估新 API 的维护成本。贡献前参阅 [贡献指南](CONTRIBUTING.md)，并在新的上游提交上重测。

## 11. 验收清单

- 记录代码版本、补丁、编译器、依赖、构建参数、二进制摘要及有效运行配置。
- 对照每条请求的完整 ID、顺序与必要的 offsets。任何差异先定位再讨论性能。
- 独立报告单次编码、Python 列表输出和 batch 吞吐，保留每轮原始数据。对小收益复测并给出区间。
- 区分本分支已提交的实现、实验候选和上游已合并功能。没有发布的实验不可当作仓库默认能力。
