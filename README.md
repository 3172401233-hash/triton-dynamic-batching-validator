# Triton Dynamic Batching Validator

这是一个零第三方依赖的 Python 确定性验证器，用来复现并验证 Triton 风格动态批处理在后端重启、队列重排、客户端取消、请求 ID 复用、模型版本混批和 batch 重试下的安全不变量。

它不是对真实 Triton 二进制的补丁，也不声称已经测量 GPU 吞吐。项目内置一个可执行的参考编排器、故障场景和虚拟时钟基准；所有并发时序都以确定性毫秒时间线运行，因此测试可重复，结果可以直接作为验收证据。

## 要解决的问题

原始描述中的故障链被拆成六组可断言场景：

- 后端重启、队列重排和取消期间仍可能接受请求。
- 用户提供的 `request_id` 被新租户复用，旧响应被错误交给新客户端。
- 两个模型版本或不同输入配置被合并进同一个 batch。
- 已取消或超时的请求仍进入推理并产生计费。
- backend 恢复后重复执行同一 batch，输出追加两次。
- 重启后的旧 backend 结果覆盖新结果。

## 保证机制

| 需求 | 实现位置 | 验证方式 |
| --- | --- | --- |
| 每个 batch 只有一个明确模型版本和兼容输入配置 | `models.py` 的 `InputConfig.compatibility_key`、`server.py::_form_batch`、`ensure_same_batch` | `tests/test_scenarios.py`、`check_batch_model_compatibility` |
| 请求身份按租户、客户端和请求 ID 隔离 | `ClientIdentity`、`RequestHandle.request_uid`、`routing.ResponseRegistry` | `check_request_id_reuse` |
| 每个请求只有一次成功输出或明确失败 | `RequestRecord` 状态机、`_settle_success`、`_settle_failure`、`verify_invariants` | 全部场景和 `verify_invariants` |
| 取消/超时不进入推理、不计费 | `cancel`、`expire_timeouts`、`_dispatch_batch` 活动成员过滤 | `check_cancellation_and_timeout` |
| batch 重试不重复推理副作用 | `BatchRecord.idempotency_key`、`retry_batch` 的 committed cache、`InferenceBackend.append_count` | `check_retry_and_restart_idempotency` |
| 重启后旧结果不能覆盖新结果 | `InferenceBackend.epoch`、`BackendExecution.backend_epoch`、`_commit_execution` fencing | `check_restart_fencing` |
| 模型切换不超过 3 秒 | `ModelVersion.switch_cost_ms` 默认 10–30ms，`Limits.switch_limit_ms=3000` | `check_model_switch_and_stable_output`、基准 SLO |
| 吞吐不低于基线 75% | `benchmark.run_benchmark` 同时运行无故障基线和混沌负载 | `tests/test_benchmark_slo.py` |
| 排队 P95 不超过 25ms | 虚拟时钟记录 `enqueued_at_ms -> dispatch_at_ms`，线性插值 P95 | 基准 JSON 的 `slo.queue_p95_ok` |
| 五类状态有固定内存上限 | `Limits` 与 `BoundedRegistry`、`BoundedQueue`、环形事件日志 | `test_domain_and_bounds.py`、`test_queue_and_cancellation_caps_are_enforced` |
| 未受影响模型输出稳定 | 确定性输出哈希包含模型、输入配置和请求路由字段，不包含易变执行序号 | `check_model_switch_and_stable_output` |

## 目录结构

```text
triton_dynamic_batching_validator/
  models.py       # 请求、身份、输入配置、模型版本、batch/response 模型
  limits.py       # 固定上限、有界 Registry/Queue、字节估算
  clock.py        # 确定性虚拟时钟
  backend.py      # 模型目录、确定性推理、backend epoch、输出追加副作用
  routing.py      # 按 server UID 映射响应和客户端邮箱
  server.py       # 队列、组批、取消、超时、重试、重启恢复、fencing
  scenarios.py    # 六个混沌场景
  benchmark.py    # 基线/混沌负载、P95 和吞吐比
  validator.py    # 完整验证入口
  __main__.py     # CLI
tests/            # unittest 回归测试，不依赖 pytest
run_checks.sh     # 编译、测试、完整 CLI 和结果断言
```

## 运行方式

环境要求 Python 3.8+，不需要安装第三方包，也不需要 GPU、数据库或网络服务。

```bash
# 完整检查：编译 + 19 个 unittest + 120 任务完整验证
bash run_checks.sh

# 只运行测试
python3 -m unittest discover -s tests -v

# 运行六个故障场景、SLO 基准并输出 JSON
python3 -m triton_dynamic_batching_validator --jobs 120

# 只运行吞吐/延迟/内存基准
python3 -m triton_dynamic_batching_validator --benchmark --jobs 120
```

`run_checks.sh` 会把完整 JSON 报告写到 `artifacts/validation-report.json`。CLI 在所有场景和 SLO 通过时返回 `0`，否则返回 `1`。

## 最近一次本机结果

在 Python 3.14.4、120 个主负载任务下，`bash run_checks.sh` 的结果为：

```text
Ran 19 tests ... OK
VALIDATION_OK checks=7 throughput_ratio=0.9247 queue_p95_ms=6.620 switch_max_ms=10.000 memory_ok=True invariants_ok=True
```

对应基准关键值：

- 无故障基线：120/120 成功，虚拟 elapsed `234.4ms`，吞吐 `511.945 requests/s`，排队 P95 `7.122ms`。
- 混沌负载：117 个主请求成功，3 个按计划取消，另有 1 个超时和 4 个 ID 复用请求；排队 P95 `6.62ms`，最大样本 `16.62ms`。
- 重启恢复扫描 39 个已提交 batch，全部走缓存重放，没有再次调用推理或追加输出。
- 吞吐比 `473.378 / 511.945 = 0.9247`，高于 `0.75` 门槛。
- 所有队列、请求记录、batch、取消记录、响应映射和 backend state 用量均低于 `Limits` 默认上限。

这些毫秒和 requests/s 是虚拟时间线中的确定性策略指标，用来证明调度参数和不变量满足阈值；它们不等同于真实 Triton/GPU 的物理性能。接入真实服务时，应把同一套身份键、batch group key、幂等 batch ID、backend fencing token 和有界状态迁移映射到实际 Triton 配置、客户端超时和持久化 journal。

## 编程接口示例

```python
from triton_dynamic_batching_validator import (
    DynamicBatchingServer,
    InputConfig,
    Limits,
    RequestSpec,
)

server = DynamicBatchingServer(Limits())
config = InputConfig(name="default", dtype="fp32", shape=(1, 8))
handle = server.submit(
    RequestSpec(
        request_id="req-1",
        tenant_id="tenant-a",
        client_id="client-a",
        model_id="alpha:v1",
        input_config=config,
        payload=b"hello",
    )
)
server.tick(force=True)
response = server.peek_client("client-a")[0]
assert response.status == "succeeded"
assert server.verify_invariants()["ok"]
```
