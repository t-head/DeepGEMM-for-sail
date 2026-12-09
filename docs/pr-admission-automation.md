# PR 准入自动化部署与维护

本工作流实现 [准入规则](pr-admission.md) 的检查与标签发布，不改变现有
`Pre-check → AI Code Review → Human Review Gate → PPU UT` 顺序，不批准或合并 PR，
也不发送外部群通知。`ready-for-owner-review` 只表示可以进入 Owner 人工评审。

## 组成

- `.github/workflows/pr-admission-events.yml`：可信事件调度器。PR 创建、更新、编辑、
  重开、草稿状态变化和关闭时撤销旧标签；open、非 draft、目标 main 的 PR 触发检查。
  PR 中人类发布/修改/删除评论也触发检查，方便补充报告；忽略 bot 评论避免递归。
  普通 Issue 评论不会启动模型。支持 fork PR，不 checkout 或执行 PR head。
- `.github/workflows/pr-admission.md`：独立 Agentic Workflow 源文件，用 Copilot
  读取规则、代码和报告，输出 H1–H8 检查表和准入结论。引擎只能读取仓库，不能写标签。
- `.github/workflows/pr-admission.lock.yml`：由 gh-aw **v1.4.8** 编译的工作流。
  同时提交编译产物和 `.github/aw/actions-lock.json`，不要手改 lock 文件。
- `.github/scripts/pr_admission.py`：确定性发布器。它接受一次结构化结果，校验完整
  检查表、阻断项、版本与材料快照后发布摘要；仅 READY 添加固定标签。
  评论和标签写权限仅在与模型隔离的 runner 中使用，脚本取自可信工作流提交。
- `.github/workflows/pr-admission-tests.yml`：在普通 PR 只读环境运行控制器回归测试。

调度器通过 GitHub `workflow_dispatch` API 触发独立的准入工作流，使用仓库默认分支
版本，不依赖外部贡献者 fork 的 workflow/token。它需要 `actions: write` 来 dispatch，
以及 `issues: write` 撤销旧标签。模型 job 不继承这些写权限。模型输出还经过 gh-aw
的 threat detection，失败或未明确成功时不发布结果。

## 上线条件

1. 先合入 [PR #321](https://github.com/t-head/DeepGEMM-for-sail/pull/321) 的准入规则，
   再合入本实现。规则文件不存在时 prepare 失败，不放行。
2. 仓库/组织允许 GitHub Actions、所引用的固定 SHA actions、GitHub-hosted Linux
   runner 与容器访问。当前选用 `copilot-requests: write` 的组织计费推理，需要组织
   已启用对应 Copilot/Agentic Workflows 能力与额度。已有 Copilot reviewer 不代表
   一定具备该能力；请由管理员核验。无需为模型提供仓库写权限的 PAT。
3. 创建标签（只需一次）：

   ```bash
   gh label create ready-for-owner-review --repo t-head/DeepGEMM-for-sail \
     --color 238636 --description '已通过硬性标准，等待 Owner 人工评审'
   ```

   发布器不会静默创建缺失标签；缺失时工作流报错。不要将这个标签当成合并授权。
4. 合入默认分支后，使用一个测试 PR 验证下文场景，再让通知消费者接入。
   该 PR 的本地测试/编译通过不代表组织计费权限或线上模型调用已验证。
5. 保护工作流、发布器与规则文件，规则变更由维护者审核。人工触发必须使用 main。
   关闭 `PR admission events` 可停止新任务；紧急停用还需取消在途的 `PR admission`
   运行、关闭该工作流并撤销现有 ready 标签，避免在途结果继续发布。

## 手动重检与故障定位

```bash
gh workflow run pr-admission-events.yml --repo t-head/DeepGEMM-for-sail \
  --ref main -f pr_number=123
```

不要直接手填 `pr-admission.lock.yml` 的 snapshot 输入。快照由可信调度器生成，包含
PR 号、head/base SHA、状态和材料哈希。PR 正文关联的本仓库 `#123` 或完整 Issue URL
所指 Issue 的正文及评论也纳入快照。跨仓库、评论内才出现的关联需求、外部可变附件
不能自动完整追踪；应在 PR 正文补充本仓库需求引用，并提供不可变测试运行记录。

prepare 和 publish 均复查快照；写标签后再复查一次。材料变化、模型失败、输出缺项、
API 出错或威胁检测失败均不能发布新 READY。标签不是事务锁，通知消费者必须核对
可信 Actions 运行、摘要中的 verdict / snapshot 和当前 head / 材料，而不能只看标签。

同一 PR 的模型任务取消旧运行，调度事件串行处理。每半小时仅检查已标 READY 的 PR：
发现需求/反馈变化或标签缺乏匹配的摘要时撤销并重检。这也覆盖没有 PR 事件的关联
Issue 编辑。运行中若材料变化导致结果丢弃，可通过上述命令或更新 PR 重新触发。
尚未 READY 的 PR 若仅更新关联 Issue，应在 PR 评论中说明或手动重检。

摘要固定标记为 `deepgemm-pr-admission:automation:v1`，仅更新 `github-actions[bot]`
发布的对应摘要，不改其他人的评论。检查结果为 NEEDS_UPDATE / NEEDS_MAINTAINER
时给出具体缺项；引擎/权限/API 级失败请查看 Actions 日志，不能解释成检查通过。

## 本地验证与重编译

```bash
python3 -m unittest discover -s .github/scripts -p 'test_pr_admission.py' -v
# 安装/使用固定版本 github/gh-aw v1.4.8 后：
gh aw compile pr-admission

git diff --check
```

编译器会解析并固定 action/container 依赖。审查源 Markdown 和控制器，并检查 lock
中的权限、可信 checkout、模型/检测依赖、标签发布步骤。升级编译器应单独审查。
Copilot CLI 固定版本由该编译器提供；v1.0.115 官方发布时间为 2026-11-24，若编译器
提示无法自动验证 release age，应人工核对适用 cooldown 策略。

合入后的验收场景：

| 场景 | 预期 |
| --- | --- |
| 文档 PR，Issue 和说明齐全 | 设备项有理由 N/A，READY 标签和摘要对应当前 SHA |
| 缺少性能 baseline / 测试 revision | NEEDS_UPDATE 评论，无 READY 标签 |
| 补齐报告后评论说明 | 自动重检，复用/更新同一摘要 |
| 新 push、转 draft 或关闭 | 旧标签撤销，draft / closed 不启动新模型任务 |
| 模型运行中修改 PR / Issue / 报告 | 拒绝旧结果；重检后才能 READY |
| fork PR 修改自身规则或脚本 | 不执行 head 代码，不用新规则自行放行 |
| 模型/API/威胁检测失败 | 无 READY；Actions 提供失败记录 |
| 在加标签瞬间 push | 发布后复查撤销旧标签，事件触发新检查 |

参考：[Agentic Workflows](https://docs.github.com/en/copilot/how-tos/github-agentic-workflows/creating-github-agentic-workflows)、
[自定义安全输出](https://github.github.io/gh-aw/reference/custom-safe-outputs/)、
[Copilot 推理认证](https://github.github.io/gh-aw/reference/engines/copilot/)。
