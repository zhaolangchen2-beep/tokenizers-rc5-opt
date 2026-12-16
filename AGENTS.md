# Tokenizers 优化项目入口

本仓库默认分支 main 保留原始 RC5 源码和项目导航。当前工作目标是将已验证的 BPE 优化及测试贡献到 huggingface/tokenizers。先读[项目接手说明](https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/codex/rc5-optimizations/AGENTS.md)，再读[验收矩阵](https://github.com/zhaolangchen2-beep/tokenizers-rc5-opt/blob/codex/rc5-optimizations/experiments/upstream-matrix/README.md)。当前进展以项目分支为准。

在普通完整克隆中先执行 `git status -sb`。工作区干净且要继续优化时执行：

```bash
git switch codex/rc5-optimizations
git log -1 --oneline
```

读取新分支根目录的 AGENTS.md，按其中的离线复查命令核对状态。若工作区有其他改动，请保留它们，可先用 `git show origin/codex/rc5-optimizations:AGENTS.md` 阅读。

- `codex/rc5-optimizations` 保存交接、实验、验收工具与固定版本优化。
- `codex/upstream-queue8` 保存独立的上游候选。切换前先看项目分支中的最新验收结论。
- 这里的 main 与 huggingface/tokenizers 的当前 main 是两条不同基线。不要在此分支直接进行上游优化测试。
