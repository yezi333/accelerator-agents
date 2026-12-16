# 本地 agent + 按需 TPU

本入口将模型调用、代码生成、roofline 推导和结果分析留在本地。编译、正确性测试、计时、autotune、profile 和最终三方复测进入 TPU 队列；worker 发布结果后退出，释放本次 job 的资源。

```mermaid
flowchart LR
  A[本地 Codex：分析和生成代码] --> B[保存请求与代码哈希]
  B --> C[SkyPilot shared-v6e 排队]
  C --> D[TPU：编译、测试或采集]
  D --> E[保存结果并退出 job]
  E --> F[本地校验、分析与下一轮]
  F --> A
```

## 粒度与取舍

- 保留五轮配置、验证 gate 和 autotune 逻辑。候选版本使用 `--action evaluate_candidate`：**编译 → 正确性及计时 → profile 合并为一个有限 job**，前置失败停止后续阶段。编译/profile 使用原 `test_kernel.py` 的完整输入，避免只通过小 shape 编译自检。
- **一次 autotune 的完整参数扫描在同一个 job 内执行**。应用最佳参数后，代码或 harness 变化则再用一次合并评估验证并采集该版本；未变化复用已完成评估。每轮通常 2–3 个 job，另有基线自检和最终三方复测；编译修复等失败重试会增加数量。5 轮顺利执行约 12–17 个 job，并非 5 个。
- 所有分析、生成和结果解释仍在本地进行。合并 job 内不调用 LLM，各硬件阶段顺序执行，完成即退出。
- 本地 agent 等待模型、修改代码时，不持有上一份 TPU 资源。可执行依赖缓存保存在节点本地 `/tmp/maxkernel-demand/<用户>/`，按环境内容哈希隔离，同节点复用，换节点需重新安装。`/models` 是 GCS 挂载，仅用于持久化产物，不用于安装或执行 Python/uv 环境。
- 使用已有池 `shared-v6e`、`tpu-v6e-1`、非 spot。反复排队可能增加总耗时；减少的是 LLM 等待期间占用 TPU 的时间。
- 远端依赖固定为：JAX/JAXLIB 0.11.0、libtpu 0.0.47、Python 3.12。没有将原库未经适配地切回 JAX 0.8.0。

## 前置条件与 workload

需要已登录团队平台的 SkyPilot Python 环境、`shared-v6e` 池及平台输出文件接口。客户端使用 `/tpu/jobs/<id>/files/result.json` 和 `TPU_OUTPUT_DIR` 约定；标准 SkyPilot 服务需提供相应适配。

PallasKernels workload 的准备依赖本仓库以外的输入：

- 外部工作目录中的 `analysis/pallaskernels-hotspot-v2.json`，包含 `source_root` 和 `cases`；每个 case 指定配置、reference、实现、registry 的相对路径及 SHA256。
- 清单对应的 PallasKernels 源码快照；准备工具会逐项校验哈希。原库源码、个人清单和生成任务包不随本仓库发布。
- `prepare_pk_tuning.py --workspace` 目前要求上述固定清单相对路径，并支持代码中声明的八种 workload；不是任意 kernel 的通用导入器。

清单和源码齐备后，从 `maxkernel/claude-code/` 执行以下示例；`/path/to/...` 都需要替换。准备单个 FlashAttention workload，不调用模型或提交 TPU：

```bash
python3 deploy/skypilot/prepare_pk_tuning.py \
  --workspace /path/to/workload-workspace \
  --output workspace/bundles/flash-attention \
  --config flash_attention --run-id flash-attention-5iter --iterations 5
```

支持的配置为 `gqa_fwd`、`gqa_bwd`、`flash_attention`、`mla_fwd`、`mla_decode`、`kda_fwd`、`kda_decode`、`muon`。Muon 的正确性覆盖完整优化器步骤及参数、动量两个输出。

## 本地安装与启动

在能连接平台的终端执行。安装写入 `workspace/.local-demand`，需要软件源网络，不提交 job 或调用模型：

```bash
bash deploy/skypilot/setup_local.sh

# macOS Apple Silicon；其他平台替换为安装器生成的 node-v22.14.0-<平台> 目录。
export PATH="$PWD/workspace/.local-demand/node-v22.14.0-darwin-arm64/bin:$PATH"
export MAXKERNEL_SKYPILOT_PYTHON="/path/to/skypilot-venv/bin/python"
export OPENAI_BASE_URL="https://your-responses-provider.example/v1"
export MAXKERNEL_MODEL="your-model-id"

workspace/.local-demand/venv/bin/python deploy/skypilot/local_agent.py \
  --job workspace/bundles/flash-attention/workdir/claude-code/pk_workload/job.json \
  --workload workspace/bundles/flash-attention/workdir/claude-code/pk_workload \
  --run-dir workspace/runs/flash-attention \
  --sky-python "$MAXKERNEL_SKYPILOT_PYTHON" \
  --codex "$PWD/workspace/.local-demand/cli/node_modules/.bin/codex" \
  --prepare-only
```

安装器单独安装 CPU Python、Node 和固定的 `@openai/codex@0.171.0-alpha.13`。不要把远端 TPU 完整 requirements 装到 Mac。`--prepare-only` 验证本地配置与 CLI 注册，不代表远端执行通过。

使用平台已有登录，按服务提供方配置上述模型地址和模型名。在 zsh 中输入密钥并启动已准备任务：

```zsh
read -rs 'OPENAI_API_KEY?OpenAI API key: '
echo
export OPENAI_API_KEY
workspace/.local-demand/venv/bin/python deploy/skypilot/local_agent.py \
  --run-dir workspace/runs/flash-attention \
  --sky-python "$MAXKERNEL_SKYPILOT_PYTHON" \
  --codex "$PWD/workspace/.local-demand/cli/node_modules/.bin/codex" \
  --resume
unset OPENAI_API_KEY
```

密钥仅供本地 Codex 使用，不写入远端 YAML/upload。再次运行同一 `--resume` 命令会恢复状态并查询已有 job。保持终端和网络连接；macOS 可使用 `caffeinate -i` 防止空闲睡眠。

批量运行可先使用 `prepare_pk_batch.py --workspace <外部工作目录> --output <新目录> --batch-id <批次名>` 生成包含全部八种 workload 的包，再运行 `run_local_batch.py --batch <生成目录>/workdir/batch.json --run-root workspace/runs/batch --sky-python <SkyPilot Python> --codex <CLI路径>`。支持 `--prepare-only` 和 `--kernels flash_attention` 等子集筛选；该本地入口串行推进任务，每个任务按需申请 TPU。

## 结果、恢复与取消

每个 `--run-dir` 保存以下产物；批量入口另外在 `--run-root` 下保存 `batch-status.json` 和各 kernel 子目录：

- `codex_host/`：本地会话、角色、事件与人工问题。
- `state.json`、各轮代码、`optimized.py`：原 pipeline 产物。
- `hardware_requests/sky_<hash>/`：状态、平台 ID、YAML、固定源码快照、日志、结构化结果。
- `iterN/hardware_evaluations/<version>/`：候选及 harness 快照、编译/测试/profile 脚本、`candidate_evaluation.json` 和设备 trace。结果绑定两个源码 SHA256，旧版本的结果不能应用到新代码；最佳版本排序使用 post-autotune 评估的实测值。
- `final_evaluation/`：最终候选快照、三方复测与 device traces。

平台名称包含用户、kernel、阶段/迭代目录和内容哈希，长名称会截断。平台 job ID 与本地 `sky_<hash>` request ID 是不同标识。在 pipeline 根目录执行（替换下方示例 ID）：

```bash
export MAXKERNEL_TPU_BACKEND=skypilot
export MAXKERNEL_SKYPILOT_PYTHON="/path/to/skypilot-venv/bin/python"
export MAXKERNEL_LOCAL_RUN_DIR="$PWD/workspace/runs/flash-attention"
workspace/.local-demand/venv/bin/python tools/tpu_client.py --queue
workspace/.local-demand/venv/bin/python tools/tpu_client.py --check_job sky_<request_hash>
workspace/.local-demand/venv/bin/python tools/tpu_client.py --cancel_job sky_<request_hash>
```

`--queue` 只读本地记录。`--check_job` 会提交 prepared 请求，对已有平台 ID 的请求只查询。queued/running 查询退出 0 表示查询正常，**不是硬件执行成功**，必须看 Status 和最终结果。取消只接受属于当前 run 的明确 request ID；也可执行 `skypilot-job cancel <平台jobID>`。

合并评估入口（先完成本 run 已提交的请求）：

```bash
workspace/.local-demand/venv/bin/python tools/tpu_client.py \
  --action evaluate_candidate --code_file "$MAXKERNEL_LOCAL_RUN_DIR/iter1/optimized.py" \
  --run_dir "$MAXKERNEL_LOCAL_RUN_DIR" --timeout 600 --submit_only
```

`--timeout` 是每个硬件阶段的执行预算，排队预算独立。保存返回的 request ID 后使用
`--check_job` 取回；相同版本有未完成请求时会接回原请求，其他未完成请求会阻止新评估。
历史已提交的单阶段请求保持原样，切换时先消费其结果；后续新版本走合并入口。
编译/正确性/采集仍是独立进程，合并的是调度分配，并不保证三个进程共享已编译的可执行对象。

Worker 发布结构化结果后，任一阶段失败或发生 worker 异常会以非零状态退出，平台应显示 FAILED。本地仍检查每个阶段的 `exit_code` 和返回阶段是否完整。不能只根据平台任务状态判断候选是否通过。

本地默认单次等待预算为 86400 秒，可设 `MAXKERNEL_SKYPILOT_WAIT_SECONDS`，与 worker 的执行超时分开。本地超时或中断后，远端 job 保留，不会自动取消或替换。

提交超时不能证明平台没有收到请求。入口保留 `submitting` 状态并拒绝隐式重提；先按保存的名称检查平台，找到原 job 后绑定：

```bash
workspace/.local-demand/venv/bin/python deploy/skypilot/on_demand.py \
  --run-dir "$MAXKERNEL_LOCAL_RUN_DIR" \
  --request-id sky_<request_hash> --adopt-job <平台jobID>
```

绑定会核对名称，不创建 job。若确认平台从未接收，当前需人工处理请求记录；没有自动解除不确定状态或重跑失败请求的选项。相同代码/阶段的失败结果也保留，避免恢复时无限重复提交。

人工 gate 仍停止流程，查看 `codex_host/pending_question.json`。使用 `local_agent.py --run-dir <kernel目录> --sky-python <SkyPilot Python> --codex <固定CLI路径> --resume --reply-file <回复文件>` 恢复该 kernel；保留启动时的 Node PATH 和模型环境。之后再恢复批量脚本。

## 数据完整性与性能口径

Worker 保存平台 `TPU_OUTPUT_DIR/result.json`，同时将结果分块写入日志。客户端优先通过平台输出文件接口下载结果；不可用时回退到 `sky.jobs.tail_logs(follow=False)` 完整任务日志。客户端校验结果身份，日志传输另校验分块完整性与 SHA256。缺块或截断不能算成功，也不会自动重算。大 profile 会增加传输量。

Linux worker 在采集后导出便携 profile sidecar（trace-viewer JSON、overview、HLO、事件表），本地分析无需加载 Linux XProf 原生扩展。原 `.xplane.pb` 保留，sidecar 记录其 SHA256。若原生 ProfileData 不可用，事件表来自 trace-viewer 转换结果，明确标注 `planes_source`，不能冒充原始 XPlane 完整事件集合。

最终复测在同一个 job 内验证 JAX reference、原库实现和 agent 最终候选，保留候选哈希与正确性探针。性能比较使用原库与 agent 的 TPU device 时间，JAX 仅作正确性参考；缺失或无法唯一归属的 trace 不产生性能评分。定义与采样方式见 [device 性能指标](../../docs/device-performance-metric.md)。

## 离线验证

测试覆盖任务生命周期、恢复和失败边界、候选版本绑定、计时及便携 profile；不调用真实模型或申请 TPU。安装测试所需的 `pytest`、`pytest-asyncio`、`fastapi`、`httpx`、`uvicorn`、`openai_runtime/requirements.txt` 及 `local-requirements.txt` 中的依赖后，在 `maxkernel/claude-code/` 执行：

```bash
python -m pytest codex_cli/tests openai_runtime/tests deploy/skypilot \
  --ignore=deploy/skypilot/test_pk_hotspots.py \
  --ignore=deploy/skypilot/test_pk_tuning.py \
  --ignore=deploy/skypilot/test_pk_adapters.py -q
```

上述三个被排除的测试需要仓库外的实验输入，目前按仓库父目录中的 `analysis/pallaskernels-hotspot-v2.json` 和 `references/PallasKernels-3a78b2bc187aa044e78df4971093cc5940772c82/` 定位文件。只有准备好匹配快照和清单后才运行它们。离线测试不代表平台、模型及 TPU 端到端链路已验证。
