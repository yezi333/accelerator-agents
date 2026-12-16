# 从 Mac Terminal 提交 MaxKernel 测试

需要把模型调用留在本地、仅在编译/测量时占用 TPU，请使用 [本地 agent + 按需 TPU 入口](ON_DEMAND.md)。下文是完整 pipeline 在 TPU job 内运行的旧入口。

本入口上传当前已改造的源码，通过原生 Codex CLI 运行原 Claude/MaxKernel 完整流程。默认自包含 BF16 512×512 matmul + bias + ReLU，1 轮、atol/rtol 0.01；不是 ADK 搜索。传 `--iterations 5` 创建正式五轮任务。

## 1. 准备上传包

需要团队平台提供的 `skypilot-job` 客户端及已登录的 SkyPilot 环境。本入口依赖共享 TPU 平台、secret 注入和 `TPU_OUTPUT_DIR` 约定，不是未经配置的标准 SkyPilot 安装即可运行。

以下从本仓库根目录执行。生成目录放在被 Git 忽略的 `workspace/` 下：

```bash
python maxkernel/claude-code/deploy/skypilot/prepare.py \
  --output maxkernel/claude-code/workspace/bundles/maxkernel-smoke-001 \
  --run-id maxkernel-smoke-001
```

准备操作不访问平台、不调用模型。输出目录必须是新目录；每个实验使用新 run-id。上传包包含原 prompts、wiki、工具和文件哈希，不含个人配置、旧 workspace 或 venv。bundle 内的示例 job 轮数会改为 1，源仓库的五轮示例保持不变。

生成的 YAML 文件名包含 pipeline、运行方式、算子和轮数。提交包装脚本以 YAML 文件名生成平台任务名，例如 `<用户>-maxkernel-codex-matmul-bias-relu-1iter-<随机后缀>`；五轮任务对应 `5iter`。

## 2. 传入 API key 并提交

Mac 默认 zsh，使用以下语法隐藏输入（不要把真实 key 写进命令历史）：

```zsh
read -rs 'OPENAI_API_KEY?OpenAI API key: '
echo
export OPENAI_API_KEY

skypilot-job run \
  maxkernel/claude-code/workspace/bundles/maxkernel-smoke-001/maxkernel-codex-matmul-bias-relu-1iter.yaml \
  --secret OPENAI_API_KEY --yes --detach-run

unset OPENAI_API_KEY
```

`--secret OPENAI_API_KEY` 由 SkyPilot 从本地环境读取，作为远端 secret 传入，客户端文档说明会在日志和 YAML 输出中脱敏。key 仍需传给所登录的团队 SkyPilot 服务；不会写入生成的任务 YAML 或源码包。若服务端不支持 secrets，提交会报错，应升级/配置服务端，不能改为明文写进 YAML。

生成的 YAML 当前默认使用代理 `https://agent.infiscale-tech.com/v1`、`gpt-5.6-sol`、reasoning high、流空闲超时 360 秒、重试 2 次。提交前按自己的服务配置修改 YAML 中的 `OPENAI_BASE_URL` 和 `MAXKERNEL_MODEL` 等非密钥字段。第一轮总预算 2 小时，五轮 4 小时，包含安装；不是对实际耗时的承诺。

## 3. 查看运行与验收

```bash
skypilot-job queue
skypilot-job logs <Managed-Job-ID>
```

结果页：`<平台服务地址>/dashboard/jobs/<Managed-Job-ID>/files`。

运行顺序：安装 Python 3.12 / 原 requirements / Node 22.14.0 / 固定 Codex CLI 版本 → 启动本次 local server → TPU 矩阵乘法检查 → 原角色注册 dry-run → 单轮完整 pipeline → 清理 server → 归档。安装会访问 Python、Node、npm 软件源；机器必须支持 Python venv、Linux sandbox 和模型代理出站访问。保留 `workspace-write`，不自动降级权限。

安装器固定 `uv==0.13.12`，保留原 requirements 的全部依赖和版本，只移除全局 PyTorch CPU extra-index，并通过 `--torch-backend cpu` 单独选择 PyTorch CPU 包。这样 `requests` 等普通依赖从默认源解析，避免 CPU 镜像的旧版本覆盖 PyPI 候选。`prepare_requirements.py` 生成临时安装输入，不修改原 requirements。

查看这些文件：

- `setup.log`：依赖或 Node / CLI 安装失败的具体原因。
- `hardware.json`：实际 TPU 设备与预检查结果。
- `preflight.log`：CLI 版本和原生角色注册检查。
- `pipeline.log`、`server.log`：模型及 TPU 执行日志。
- `summary.json`：最终状态与原宿主结果；成功必须 `status=completed`、`exit_code=0`、`host_status.has_valid_candidate=true`。
- `run.tar.gz` 和校验和：workspace 中的 state、各轮代码、正确性 / 调优 / profile 产物、原始 trace、宿主会话和源码哈希清单。

此旧入口默认的 matmul 示例用于启动检查；当前 worker 的正式排名要求原 PallasKernels 基准和 device 指标，因此不能将该示例当作已完成的库性能对比。正式评测使用 [按需入口](ON_DEMAND.md) 及完整 PallasKernels workload。当前不支持缺失文件的 external evaluation 或不兼容的 torch_xla TPU 评测路径。

## 生命周期与限制

平台模式仅连接本次 server，禁用全局 pkill、全局 TPU 锁清理和共享 `/tmp` trace 扫描。8000 端口被占用时失败，不复用未知 server。本地运行根目录为 `/tmp/maxkernel-skypilot/<run-id>/claude-code`；运行结束归档到服务端注入的 `TPU_OUTPUT_DIR`。未配置持久化输出目录会立即失败。

退出 2 / `needs_input` 表示原人工 gate，归档会保留 pending question，不会自动批准。本次入口是首次 smoke / 五轮测试启动器，**没有实现跨平台 job 的自动恢复或周期检查点**；需要人工确认时先下载归档，后续根据 pending question 处理。不能直接再次提交相同 YAML 当成恢复。正常结束、普通失败和可处理信号会尝试归档，SIGKILL、机器故障或平台不提供清理宽限期时可能只有已写出的日志与状态。

平台可能展示资源价格估算或默认 runtime_version；这些输出不证明 job 已成功运行，也不证明路由到哪台机器。以 Managed Job 状态和实际计算日志为准。

## 本地验证

```bash
# 从仓库根目录进入；需要 pytest / fastapi / httpx / openai。
cd maxkernel/claude-code
python deploy/skypilot/test_platform.py
python -m pytest codex_cli/tests -q
```

离线验证覆盖进程清理边界、trace 范围、server 归属校验、退出码、密钥日志脱敏、归档内容和上传哈希。真实 TPU、依赖安装、CLI Linux sandbox、模型代理兼容性与性能仍需平台实测。
