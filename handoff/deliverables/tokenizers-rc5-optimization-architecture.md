# Tokenizers RC5 优化架构设计

| 项目 | 版本 |
|---|---|
| 上游基线 | Hugging Face Tokenizers `v1.0.0-rc.5`，`1915b16c` |
| 设计对应提交 | `codex/rc5-optimizations` 的 `5a24e535` |
| 构建工具链 | Rust 1.100.1 |
| 性能验证 | AMD EPYC 9654 与鲲鹏 950 7592C（204），固定 Qwen 词表和五条 512K 中文请求 |

本文以固定提交中的源码为准。目标是降低长请求的编码延迟，保持 RC5 的切分语义和 token ID 顺序，并在 204 上保留 CinderX 测试保护。源码链接指向设计对应的提交。 [分支快照][head] · [优化进度与实验来源](../benchmarks/rc5-hardware-cause/rc5-optimization-status.md)

| 提交 | 主要变更 |
|---|---|
| `eb2b3887` | 固定 Rust 1.100.1 |
| `265a6893` | 完整 span 分片、x86 Qwen 融合预分词与 NFC 快检 |
| `9839d0fa` | 增加 AArch64 SVE2 后端，抽出两端共用的前处理逻辑 |
| `1619e7af` | Python `encode(output=...)` |
| `6706ca5a` | 细分片、冷表过滤与哈希、单元素热队列 |
| `5a24e535` | 恢复单元素热队列 |

## 1. 总体调用链

```text
Python CompiledTokenizer.encode
  → encode_one → Rust Tokenizer::encode
  → parallel::encode 选择串行执行或线程池
  → encode_sequence_into
      → 提取未归一化的 added/special token
      → 对普通文本做归一化（NFC 可走 SIMD 快检）
      → 提取归一化文本中的 added/special token
      → 预分词（识别到 Qwen grammar 时可走融合 SIMD）
      → 依据完整 span 列表分片，或直接串行 tokenize_spans
          → BPE 词缓存和词表快捷路径
          → 对需合并的词片，执行 multipass 或 hot/cold queue
              → 密集 pair 索引或经过拒绝过滤的精确冷表
          → 按片序汇集 token
  → 截断、后处理和填充
  → 按 encoding / list / numpy 生成 Python 返回值
```

归一化、预分词与 BPE 分片在已提交版本中依次执行。分片内并行前处理、逐 worker 绑核、20 字节队列条目、NEON 词缓存标签掩码、1K 槽词缓存和小型 SIMD 冷排序属于实验组合。 [Python 入口][pyencode] · [Rust 编码入口][encode] · [序列处理][pipeline] · [本地实验组合](../benchmarks/rc5-hardware-cause/rc5-optimization-status.md)

## 2. 按完整预分词片并行 BPE

**原理。** BPE 在每个预分词片内部选择相邻 pair 进行合并。一串文本能否并行由实际的 span 边界决定。分片仅截取按顺序排列的 span 下标区间，`PreTokens::subrange` 让子片复用原文本及其字节位置。一个超长 span 始终由一个任务处理，任务内部的合并依赖仍按原算法执行。

**入口与执行。** Cargo 的 `parallelism` 功能下，`parallel::encode` 在成功获取线程池、输入是单条原始文本、模型为 BPE、输入至少 256 KiB 且 `HF_PAR_BPE=1` 时传入 span 级线程池。`encode_sequence_into` 对每个普通文本段完成归一化和预分词后尝试分片。该段的归一化文本至少需 256 KiB，并且至少有 8,192 个 span。规划器按目标字节位置用 `partition_point` 找 span 下标，跳过重复和末尾切点。没有有效切点时，该文本段走原有串行编码路径。

**顺序与并发。** 每个 Rayon 任务获取独立的 scratch 借用和输出缓冲，模型表供各任务共享读取。对有序的 range 列表使用 indexed parallel iterator，先按 range 顺序收集结果，检查成功后再依序追加。特殊 token 仍由外围遍历按原顺序写入，截断和模板后处理在组装后执行。测试覆盖并行与串行输出相同，以及不可拆分的 span 回退。 [并行入口][parallel-entry] · [分片规划与汇集][shards] · [span 子区间][subrange] · [管线接入][pipeline-shard] · [顺序与回退测试][shard-test]

## 3. 细分片与 SMT

**原理。** 原型将目标分片字节量从 128 KiB 调到 48 KiB，并将目标任务上限由线程数的 2 倍提高到 4 倍。较多任务让早完成的 Rayon worker 可以继续取其他片，降低各片 BPE 工作量差异造成的等待。一个 span 的大小仍是最小不可拆工作量，所以 48 KiB 是规划粒度。

**配置。** `parts = min(4 × worker 数, ceil(该段字节数 / 48 KiB))`。切点向现有 span 边界对齐后，实际片数可能更少。线程池默认取系统报告的可用并行度，也可由 `set_num_threads` 设置。benchmark 在 8 个物理核上从 8 线程切换到 16 个逻辑线程，同时调整粒度，表中的收益为组合变化。 [规划参数][shards] · [线程池与线程数][thread-pool]

## 4. Qwen 融合预分词与 NFC 快检

### 4.1 Qwen 融合预分词

**原理。** RC5 的通用 BitCannon 路径先生成整段逐字节 tags，再由语法状态机消费。融合路径在 64 字节窗口内直接生成 UTF‑8 continuation 掩码和三个 Qwen 分类位平面，供原有 `cl100k_blocks` 边界状态机消费。查表语义来自现有的 `tag_at` 和 `LUT`，Qwen 的 `digit_cap=1` 保持与原语法一致。

**选择与回退。** `Split::pre_tokenize` 要求识别到 `Cl100k { digit_cap: 1 }`、`Isolated` 模式、非反转、文本至少 256 字节，并通过环境开关和 CPU 能力检查。共享 `Provider` 最多缓存 32 个连续分类块，每个完整窗口保证有两个前瞻字节。遇到未覆盖的字符类别或输入尾部时，按原文执行通用逐块分类。跨块续字节通过前块分类种子和掩码传播继承类别。 [入口][split] · [scratch 接入][split-scratch] · [共同边界状态机][qwen-entry] · [块缓冲、回退和跨块处理][qwen-provider]

| 平台 | 实现 | 源码 |
|---|---|---|
| x86‑64 | AVX‑512F/BW/VBMI。比较 ASCII、continuation、常见汉字及查表区间，使用双向量字节置换处理 128 项查找表，随后产生类别掩码。 | [`qwen_avx512.rs::classify64`][qwen-x86] |
| AArch64 小端 | SVE2 以当前向量长度用谓词遍历 64 字节块，生成 continuation 与待查表掩码。常见 Han 使用固定类别，ASCII 与三个映射区间在命中位置逐项查表再写入位平面。 | [`qwen_sve2.rs::classify64`][qwen-arm] |

### 4.2 NFC SIMD 快检

**原理。** SIMD 只认定能证明为 NFC 已规范化的字符前缀。扫描使用 UTF‑8 字节范围识别 ASCII、常见 Han 和若干标点与全角字符区间。SIMD 渠道未覆盖的字符逐个检查 canonical combining class 为 0 且 `NFC_QC=Yes`，并从完整字符边界继续。组合附加符、需要组合的 Hangul 边界及保留的区间例外会进入 RC5 的 NFC 流程。

**返回语义。** `NFC::normalize` 在文本至少 256 字节、开关启用且 CPU 支持时尝试 `nfc_simd::quick_yes`。整个字符串通过时直接返回借用的输入。未通过时执行已有的 `is_nfc_quick`，需要归一化时用 `nfc().collect()` 生成结果。AVX‑512 版按 64 字节加两字节前瞻扫描，SVE2 版以带谓词的加载和 `brkb/cntp` 找到未知字符前缀。测试覆盖 BMP SIMD 接受范围、跨块组合符和 Hangul。 [NFC 入口][nfc] · [共享判断与测试][nfc-simd] · [AVX‑512 后端][nfc-x86] · [SVE2 后端][nfc-arm]

## 5. BPE 冷 pair 查表

`BpeTables::get_value` 根据两个内部 symbol ID 路由。两者均小于 512 时查密集索引，其余 pair 组成 `(left as u64) << 32 | right as u64` 进入 `MphfMap`。返回值保留 BPE rank、产物 ID 和 SAFE 位，`u64::MAX` 表示不可合并。 [路由及返回值][router] · [冷表实现][pairmap]

### 5.1 分块双比特拒绝过滤

建表时按冷 pair 数量计算过滤器长度 `next_power_of_two(max(1, ceil(keys / 8)))`，每槽为一个 `u64`。对 key 的过滤哈希 `h`，使用 `(h >> 12) & (len - 1)` 选槽，低 12 位各取六位定位两个 bit。建表对所有实际 key 设置这两位，查询用一次过滤槽加载检查两位是否齐全。任意一位缺失时直接返回未命中。两位齐全时才定位精确槽并核对完整 key。哈希碰撞可能增加精确查询，最终命中仍由完整 key 决定。 [构建与查询][pairmap]

### 5.2 精确索引改用 splitmix64

将打包的整数 pair 先经 `splitmix64`，再交给 PtrHash 构建或计算槽位。该函数由可逆的右移异或和奇数乘法组成，64 位整数混合结果保持一一对应。PtrHash 对建表集合安排精确槽位，集合外的查询仍可能得到已有槽位编号。每个槽存储原始 key 和完整合并值，读路径始终核对原始 key，序列化也可按 key 枚举合并规则。 [`splitmix64`][splitmix] · [PtrHash 构建和原始键校验][pairmap]

### 5.3 Arm CRC32C 拒绝过滤

在 `target_arch = "aarch64"` 且编译目标启用 `crc` 时，`filter_hash` 用 `__crc32cd(0, key)` 生成过滤索引和 bit 位。建表与读取调用同一函数。其他目标用 `splitmix64` 计算过滤哈希。精确槽位仍由 `splitmix64 + PtrHash` 计算，完整 key 比较保持一致。CRC32C 的适用范围由编译目标决定，面向 204 的构建可用 `-C target-feature=+crc`；SVE2 前处理另由运行时能力检查决定。 [过滤哈希选择][filter-hash] · [Arm benchmark 构建脚本](../benchmarks/rc5-hardware-cause/build_cumulative.sh)

## 6. 单元素热队列

**原理。** 长词片的初始 pair 进入 cold 向量，排序一次后依次读取。合并产生的新邻居 pair 进入 hot 队列。热队列仅有一项时把编码后的 key 放在 `hot_single: Option<u64>`，省去堆操作。第二项进入时将旧项和新项按 `min/max` 排序放入小根堆；堆弹出后只剩一项时再收回单槽。单槽与非空堆互斥，`clear` 在下一个词片前清空两者。

**顺序与失效处理。** 每个 key 为 `rank << 32 | entry_index`。每次比较 cold 游标和 hot 最小值，先处理较小的 key。等 rank 时 entry 下标更小的 pair 优先，从而保持词内顺序。合并时沿邻居链接更新 arena，已排队的旧 key 仍由当前 rank 校验过滤。BPE 按词片特征选择 `multipass` 或该队列；单元素槽作用于队列路径。测试覆盖单槽与堆之间往返、与 cold 优先级交错以及清空。 [BPE 引擎选择][merge-word] · [队列合并引擎][queue-engine] · [单槽状态与 push/pop][queue-state] · [单槽回归测试][queue-test]

## 7. 开关与观测

| 配置 | 作用 |
|---|---|
| `HF_PAR_BPE=1` | 满足模型、输入及 span 条件时启用 BPE 分片 |
| `HF_FUSED_SIMD=1` | 请求 Qwen SIMD 预分词。未设通用变量时读 `HF_FUSED_AVX512` 或 `HF_FUSED_SVE2` |
| `HF_NFC_SIMD=1` | 请求 NFC SIMD 快检。未设通用变量时读 `HF_NFC_AVX512` 或 `HF_NFC_SVE2` |
| `HF_PAR_BPE_TRACE=1` | 输出字节数、span 数、线程数和实际分片数 |
| `HF_FUSED_TRACE=1`、`HF_NFC_TRACE=1` | 输出融合与回退块数、NFC accept/decline 和 SIMD 覆盖字节 |

上述开关用 `OnceLock` 缓存，A/B 通过独立进程切换。计时关闭诊断输出。204 按 benchmark 的核与 NUMA 绑定、内存上限和竞争检测规则运行。 [分片配置][parallel-entry] · [Qwen 开关][qwen-provider] · [NFC 开关][nfc-simd] · [204 保护脚本](../benchmarks/rc5-arm204-20261202/verify204.py)

## 8. Python 输出接口

分支还包含 `CompiledTokenizer.encode(output=...)`，与七项原生编码优化共享同一 Rust 编码路径。参数为仅限关键字，默认 `"encoding"` 返回完整 `Encoding`，`"list"` 将原生 IDs 转为 Python 整数列表，`"numpy"` 通过 `numpy.from_dlpack` 返回一维 `int64` 数组。只有 NumPy 模式才导入 NumPy。Rust 编码期间释放 GIL，随后构造返回对象。DLPack 导出将内部 `u32` IDs 转换并复制到拥有所有权的 `Vec<i64>`，缓冲生命周期由 DLPack 管理。非法输出类型返回 `ValueError`。这项变更影响返回值物化，端到端输出测试与原生编码 P50 分开记录。 [Python 参数和分派][pyencode] · [DLPack 入口][dlpack-entry] · [缓冲与生命周期][dlpack] · [接口测试][py-test] · [输出格式 benchmark](../benchmarks/rc5-arm204-20261202/encode-output-summary.json)

## 9. 已提交优化的累加验证

五条 512K 中文请求，同一累加矩阵，计时为原生编码 P50。每行百分比为相对上一阶段的延迟改善。Qwen 融合与 NFC 快检在这一阶段一起开启。

| 累加阶段 | 9654 P50 | 204 P50 |
|---|---:|---:|
| 完整预分词片分片 | 46.47 → 15.74 ms（+66.12%） | 51.88 → 18.95 ms（+63.47%） |
| 细分片 + SMT | 15.74 → 14.13 ms（+10.24%） | 18.95 → 17.09 ms（+9.83%） |
| Qwen 融合 + NFC 快检 | 14.13 → 6.85 ms（+51.50%） | 17.09 → 9.08 ms（+46.84%） |
| 双比特过滤 | 6.85 → 6.57 ms（+4.08%） | 9.08 → 8.67 ms（+4.53%） |
| splitmix64 | 6.57 → 6.56 ms（+0.14%） | 8.67 → 8.34 ms（+3.86%） |
| Arm CRC32C 过滤 | 6.56 → 6.58 ms（−0.30%，同轮对照） | 8.34 → 8.19 ms（+1.82%） |
| 单元素热队列 | 6.58 → 6.49 ms（+1.44%） | 8.19 → 8.16 ms（+0.36%） |

恢复单元素热队列后，9654 上 41 项 Rust BPE 测试通过。双平台 12 轮实验组合复测的 4.04 / 4.96 ms 含第 1 节列出的附加实验项。 [累加矩阵](../benchmarks/rc5-hardware-cause/cumulative-summary.json) · [恢复后复测](../benchmarks/rc5-hardware-cause/restore-summary.json)

[head]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/tree/5a24e53545ac8bff4fd40325e743d60495141222
[pyencode]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/bindings/python/src/compiled.rs#L106
[encode]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/tokenizer/pipeline/mod.rs#L658
[pipeline]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/tokenizer/pipeline/mod.rs#L778
[parallel-entry]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/tokenizer/pipeline/parallel.rs#L515
[shards]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/tokenizer/pipeline/parallel.rs#L33
[subrange]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/tokenizer/pipeline/pre_tokenizer.rs#L77
[pipeline-shard]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/tokenizer/pipeline/mod.rs#L827
[shard-test]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/tokenizer/pipeline/mod.rs#L2014
[thread-pool]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/utils/parallelism.rs#L88
[split]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/pre_tokenizers/split.rs#L159
[split-scratch]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/tokenizer/pipeline/pre_tokenizer.rs#L148
[qwen-entry]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/bitcannon/src/models/cl100k.rs#L65
[qwen-provider]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/bitcannon/src/models/qwen_fused.rs#L15
[qwen-x86]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/bitcannon/src/models/qwen_avx512.rs#L17
[qwen-arm]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/bitcannon/src/models/qwen_sve2.rs#L20
[nfc]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/normalizers/unicode.rs#L43
[nfc-simd]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/normalizers/nfc_simd.rs#L15
[nfc-x86]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/normalizers/nfc_avx512.rs#L21
[nfc-arm]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/normalizers/nfc_sve2.rs#L18
[router]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/models/bpe/tables.rs#L263
[pairmap]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/models/bpe/pair_map.rs#L35
[filter-hash]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/models/bpe/pair_map.rs#L9
[splitmix]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/utils/perfect_hash.rs#L28
[merge-word]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/models/bpe/model.rs#L176
[queue-engine]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/models/bpe/merge_hot_cold_queue.rs#L36
[queue-state]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/models/bpe/merge_hot_cold_queue.rs#L91
[queue-test]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/tokenizers/tk-encode/src/models/bpe/merge_hot_cold_queue.rs#L272
[dlpack-entry]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/bindings/python/src/encoding.rs#L80
[dlpack]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/bindings/python/src/dlpack.rs#L115
[py-test]: https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/5a24e535/bindings/python/tests/test_encode_output.py
