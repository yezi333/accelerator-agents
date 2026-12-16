# TPU 性能指标：device 时间

性能评测统一使用 device 时间。框架指标版本为 `tpu_device_module_v1`。

- 报告单位 µs；兼容现有 pipeline 的 BASE_TIME / RESULT_TIME / PERF_METRICS 字段仍用 ms，其数值现在全部来自 device 时间。
- 在 TPU trace 的 `/device:TPU:0` → `XLA Modules` 轨道上，读取完整编译函数每次调用的 `device_duration_ps / 1e6`。这包含函数内所有 kernel 和内部设备同步；不累计嵌套或重叠的 XLA Ops。
- 排除编译、预热、Python dispatch、主机同步等待和调用间排队。device 时间仍是 profiler 环境下的测量，不代表模型端到端延迟。
- 默认每个实现预热 5 次、采集 2 轮，每轮 10 次完整调用；每次调用末尾同步以隔离样本。主指标为全部 20 个设备样本的中位数，保留每轮值及 min/max。
- 最终验证对 JAX / 原 PallasKernels / agent 使用同一输入、精度和正确性要求；原库与 agent 的性能对比在同一设备执行，第二轮反转实现顺序。加速比 = 原库 device median / agent device median。
- 一次完整调用必须对应一个完整 XLA module 事件，目前仅支持单 TPU。缺失、重复、截断、重叠或无法归属的事件，以及错误设备数，均不生成性能评分；绝不回退到 host 时间。
- 编译/正确性通过不等于获得有效性能指标。autotune、历史排名、最终候选检查都要求该 metric 标识。旧 host 值只能保留为诊断，不参与新排名。
- 保留 XPlane SHA256、模块名、设备逐次样本和候选身份。框架 helper 代码也纳入候选评测身份，变更计时方法不会复用旧缓存。

实现：tools/device_timing.py；harness 装配时嵌入 helper；select_best_config.py 仅选择 device 指标；deploy/skypilot/pk_evaluate.py 用统一 helper 进行三方比较。


## 性能基准（统一）

性能基准固定为原 PallasKernels 库实现：`performance_baseline=pallaskernels`。BASE_TIME 是原库 device 时间；SPEEDUP = 原库 device 时间 / agent device 时间。JAX 仅作正确性参考，不进行性能选优或作为加速比分母。原库代码和配置随请求快照上传、校验哈希，保持原 tiling。每次测速前验证原库输出和 TPU Pallas custom call。不能将上一轮 agent 版本当作原库基准。
