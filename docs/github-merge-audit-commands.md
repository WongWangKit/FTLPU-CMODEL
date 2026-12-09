# GitHub 合并审计：团队调用命令

技能目录：`.agents/skills/github-merge-audit/`。规则入口：[SKILL.md](../.agents/skills/github-merge-audit/SKILL.md)。

本仓库的 C++ 入口、CMake 配置和 CTest 检查说明见 [CMODEL 适配](../.agents/skills/github-merge-audit/references/ftlpu-cmodel.md)。

检查两个独立目标：

1. **当前版本**：同一功能只保留一套实现，正式入口实际接入它；包括最近没有修改的旧副本。
2. **近期历史**：逐次检查最近的提交，识别 `旧版 A → 新版 B → 又恢复 A`，包括部分恢复、改名复制及入口切回旧实现。后来修复的历史事件也要列出，明确授权的回滚单独注明。

## 使用前

首次获取仓库，在终端运行：

```bash
git clone https://github.com/WongWangKit/FTLPU-CMODEL.git
cd FTLPU-CMODEL
```

已有克隆时，在工作区干净、当前分支为 `main` 的情况下更新：

```bash
git pull --ff-only origin main
```

保留 Git 提交历史；下载 GitHub 源码 ZIP 无法提供本地历史检查所需的 `.git` 数据。辅助脚本依赖 Git 和 Python 3.10+；CMODEL 行为验证需要 CMake、CTest 和 C++20 编译器。

在 Codex 中打开仓库根目录，调用本仓库的技能。如果同时有同名个人技能，可以明确指定 `.agents/skills/github-merge-audit/SKILL.md`。

下面的代码框是**复制到 Codex 聊天框的任务指令**，不是终端命令。上传技能不会自动启动 GitHub 检查。

## 检查 GitHub 最新 main（推荐）

```text
使用 $github-merge-audit，按本仓库的
.agents/skills/github-merge-audit/SKILL.md 检查：
https://github.com/WongWangKit/FTLPU-CMODEL

先获取并记录远端 main 最新提交的完整 SHA，以此为固定审计目标。
不要把本地旧 HEAD 当作远端最新版本，也不要覆盖本地未提交的修改。

1. 检查目标版本完整源码树：同一功能是否只保留一套实现，
   正式入口、构建文件和接口是否实际使用它；不能只检查最近的 diff。
2. 审计目标沿第一父链最近 5 次提交，并保留之前的起点快照。
   逐次检查是否发生新版实现被恢复成旧版，包括部分逻辑恢复和入口切回。
   遇到合并提交，同时检查其他父提交是否有实现被覆盖。

按 references/ftlpu-cmodel.md 分别追踪公开 CModel、TspSliceSystem、
Native 算子/MoE 路径，核对实际 CMake 配置、头文件解析和 CTest 覆盖。
不能只凭 include/ftlpu/rtl 下的单元测试通过就认定整机已经接入。

分别给出“当前版本唯一性与接入”和“近期历史回退检查”的结论，
附文件位置、提交 SHA、接入证据、验证命令及实际结果。
发生过但后来修复的回退仍须列出；历史或工具不足时标为“未证实”。
只检查，不修改项目代码，不提交、不推送、不向 GitHub 发评论。
```

## 检查当前本地版本

```text
使用 $github-merge-audit，按本仓库的
.agents/skills/github-merge-audit/SKILL.md 检查当前本地仓库。

以当前 HEAD 的完整 SHA 为目标，只审计已提交的代码；
单列工作区是否存在未提交修改，不把它混入已提交版本的结论。
检查目标版本完整源码树的实现唯一性和正式接入，
并逐次审计最近 5 次主线提交是否出现“改成新版后又恢复旧版”。
读取 references/ftlpu-cmodel.md，同时核对公开块模型、整机和算子入口。
分别报告当前状态和历史记录，附文件/提交证据及验证结果。
只检查，不修改项目代码，不提交、不推送。
```

## 检查指定 PR

将 `<PR 链接>` 替换为实际地址：

```text
使用 $github-merge-audit 检查这个 PR：<PR 链接>
使用本仓库的 .agents/skills/github-merge-audit/SKILL.md。
固定并报告 PR 的 base/head SHA；如已合并，再检查实际合并结果 SHA。
检查目标版本的实现唯一性、正式接入，以及最近 5 次相关提交中的实现回退。
读取 references/ftlpu-cmodel.md，按受影响功能核对 C++ 公共入口和整机路径。
分别报告当前版本和历史检查结论，列出具体文件及提交证据。
只检查，不修改代码、不合并、不推送、不发评论。
```

## 如何读结果

- **通过**：两项均有充分证据支持；必要的接入和行为验证已完成。
- **不通过**：存在已确认的重复实现、未接入、接口错误或意外回退等问题。历史中发生意外回退后又修复，会单列为“发生过，当前已修复”。
- **未证实**：缺少历史、工具、依赖或行为证据，不能当成通过。

`scripts/collect_evidence.py` 是证据收集辅助工具，不独立作最终裁决；退出码 0 或 `NOT_EVALUATED` 不代表审计通过。默认窗口是 5 次主线提交，可在任务中改为 10 次或明确的提交范围。
