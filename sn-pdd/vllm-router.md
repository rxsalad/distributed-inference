# vllm-router 简介

> 版本:本环境安装的是 vllm-router 0.1.18.1(Rust 实现的二进制,Python 入口 `python3 -m vllm_router.launch_router`,运行时进程名 `vllm::router`)。
> 说明:参数来自 `--help`;标"实测"的是在本环境验证过的;标"推测/未验证"的没有读源码或没有测过。

## 1. 一句话

放在多个 vLLM 实例前面的**请求分发层**:对外是一个 OpenAI 兼容端点,对内按策略把请求转发给后端 worker;在 PD 分离部署里,还负责把一个请求拆成"P 阶段 + D 阶段"并串起来。来源:由 SGLang model gateway fork 修改而来,面向 vLLM。

## 2. 主要功能

| 功能 | 说明 |
|---|---|
| 负载均衡 | 多个聚合副本之间分发请求(`--worker-urls`) |
| PD 分离编排 | 把请求拆给 P 和 D,传递 KV 传输参数(`--vllm-pd-disaggregation`) |
| 多种路由策略 | round_robin、random、least_load、power_of_two、cache_aware(默认)、kv_aware 等 |
| 缓存感知路由 | 按前缀命中把请求送到已有缓存的 worker(cache_aware / kv_aware) |
| 容错 | 重试、熔断、worker 健康检查 |
| 流控 | 并发上限、排队、超时、令牌限速 |
| 观测 | Prometheus 指标、日志 |
| 服务发现 | 在 K8s 里按 label 自动发现 worker(`--service-discovery`) |
| 其他 | 会话亲和、WASM 中间件、API key 鉴权、多模型(IGW 模式) |

## 3. 工作原理

### 3.1 普通模式

客户端请求 → 路由器按策略选一个 worker → 转发 → 把 worker 的(流式)响应原样回传。

### 3.2 PD 分离模式(实测)

```
客户端 ──▶ 路由器 ──①──▶ P   (max_tokens=1, do_remote_decode=true)
                 ◀─②─── P   返回 kv_transfer_params(block id、引擎 id、host/port、token 数)
                 ──③──▶ D   (原始请求 + kv_transfer_params)
                              D ──④── 经 NIXL 直接从 P 拉 KV ──▶ P
客户端 ◀── 流式 token ──── D
```

要点:
- KV 数据在 P 与 D 之间点对点传输,**不经过路由器**;路由器只传"KV 在哪"的元数据。
- D 收到的是**完整 prompt**(自己分词),P 的首 token 不会传给 D;D 重算最后一个 prompt token 来采样第一个输出 token(vLLM 调度器的行为)。
- 客户端看到的首 token 由 D 返回,所以 TTFT ≈ P 阶段 + D 阶段 + 路由器开销。
- `--help` 里没有"P 完成后路由器先返回首 token"或"路由器分词后转发 token id"的开关(二进制里有 `return_token_ids` 等字符串,作用未验证)。

### 3.3 路由策略

`--policy` 选择;PD 模式下 P 和 D 默认继承,可用 `--prefill-policy`、`--decode-policy` 分别指定。

| 策略 | 原理 |
|---|---|
| `round_robin` / `random` | 无状态轮询 / 随机。行为简单可预期,做性能趋势实验用 |
| `least_load` / `power_of_two` | 选当前负载最小的 / 随机取两个选较小的 |
| `consistent_hash`、`sticky_least_loaded` | 会话亲和、一致性哈希 |
| `cache_aware`(默认) | 路由器为每个 worker 维护一棵**前缀树**,记录"发给过它哪些 prompt";新请求选前缀匹配最长的 worker。这是**估计**(不知道 worker 缓存是否已淘汰)。负载差过大时(`--balance-abs-threshold` 64 且 `--balance-rel-threshold` 1.5)放弃亲和,改按负载均衡;前缀树有字符数上限和定时淘汰(`--max-tree-size`、`--eviction-interval-secs`) |
| `kv_aware` | 订阅 worker 通过 **ZMQ** 发布的 **KV 块增删事件**(`--kv-event-source`、`--kv-event-block-size` 等),据此知道每个 worker 缓存里**真实**有哪些块,再结合主机内存/外部/磁盘各层的折扣系数(`--kv-penalty-*`)算成本选 worker |

- `cache_aware`、`kv_aware` 都要按 token 做前缀匹配,因此路由器会向候选 worker 请求分词(`/render` 或 `/tokenize`),`--prefix-preparation-timeout-ms`(默认 1000)是等待上限。
- 这两种策略的前提是**有可复用的前缀**(多轮对话、共享系统提示词)且开了 prefix caching。我们的实验关了 prefix caching、用随机 prompt,收益为零,所以用 `round_robin`。
- 以上对 cache_aware / kv_aware 的描述来自参数说明,算法细节(成本公式、vLLM 侧要开哪些参数才会发布 KV 事件)没有核实。

### 3.4 与 llm-d EPP 的关系(凭印象,未核实)

思路类似:都做感知 KV 缓存的路由,都可订阅 KV 事件。区别在形态:vllm-router 是自带转发的独立代理;llm-d 的 EPP 是挂在 Envoy/Gateway 上的"只选 endpoint"的调度器,依赖 K8s 与 Gateway API Inference Extension。

## 4. 常用参数

| 参数 | 作用 |
|---|---|
| `--host`、`--port` | 监听地址(默认 127.0.0.1:30000;容器里要用 `0.0.0.0`) |
| `--kv-connector {nixl,mooncake,mooncake-v2,moriio}` | PD 模式的 KV 传输协议;vLLM 侧用 NixlConnector 时选 `nixl` |
| `--disable-retries` | 关闭重试。压测必须关,否则失败请求被悄悄重发,掩盖错误 |
| `--request-timeout-secs` | 单请求超时 |
| `--max-concurrent-requests`、`--queue-size`、`--queue-timeout-secs` | 并发上限与排队 |
| `--disable-circuit-breaker`、`--cb-*` | 熔断器 |
| `--health-check-*` | 对 worker 的健康检查 |
| `--prometheus-port` | 路由器自己的指标 |
| `--service-discovery`、`--selector` | K8s 服务发现 |
| `--api-key`、`--log-level`、`--log-dir` | 鉴权与日志 |

## 5. 启动示例

聚合副本:

```bash
python3 -m vllm_router.launch_router --host 0.0.0.0 --port 8000 \
  --policy round_robin --disable-retries \
  --worker-urls http://127.0.0.1:8300 http://127.0.0.1:8301
```

PD 分离(2P:2D):

```bash
python3 -m vllm_router.launch_router --host 0.0.0.0 --port 8000 \
  --vllm-pd-disaggregation --kv-connector nixl \
  --policy round_robin --disable-retries \
  --prefill http://127.0.0.1:8100 --prefill http://127.0.0.1:8101 \
  --decode  http://127.0.0.1:8200 --decode  http://127.0.0.1:8201
```

(`--prefill URL [bootstrap_port]` 的第二个参数是 Mooncake 等需要的 bootstrap 端口,NIXL 不用。)

## 6. 性能与时延

**官方博客**(vLLM 团队自测,未见独立复现):

| 测试 | 吞吐 | TTFT |
|---|---|---|
| Llama 3.1 8B,8P+8D | 比 llm-d 高 25%,比 K8s 原生 round-robin 高 100% | 与 K8s 原生接近,比 llm-d 快 1200 ms |
| DeepSeek V3,1P(TP8)+1D(TP8) | 与 llm-d 接近,比 K8s 原生高 100% | 比 llm-d 和 K8s 原生快 2000 ms |

正文只有相对值,没有硬件、负载、输入输出长度和绝对数(数字在图片里)。

**路由器自身开销**(仓库 PR #290,mock worker、不跑模型、16 vCPU):请求体 200 B 到 16 KiB,并发 1 时平均开销约 **80–95 µs**,并发 64 时约 **2–3 ms**。没有 PD 模式数据。

**本环境实测**(1P:1D、并发 1、文本 prompt):路由器相对"直连两阶段"多约 **+19 ms(1K 输入)/ +58 ms(8K 输入)**。这比上面的 CPU 开销大两个数量级,说明主要不是路由器的 CPU 开销;可能来自两阶段串行的额外往返、更大请求体的转发解析等,**未拆分验证**,且"直连两阶段"对照脚本与路由器的实现细节未必完全一致。

## 7. 与官方示例代理 `toy_proxy_server.py` 的对比

`toy_proxy_server.py`(已拷入本目录)是约 300 行的 Python 示例代理(FastAPI + httpx),文件头带 vLLM 项目的版权声明;具体来自哪个版本、与新版文档里的 `disagg_proxy_demo.py` 的关系未核实。

相同点:同样是两阶段(P 取 `kv_transfer_params`,再发给 D 流式返回);同样不传首 token;KV 同样点对点传输。

| | toy_proxy_server.py | vllm-router |
|---|---|---|
| 实现 | Python 单进程 asyncio,请求体 JSON 解析在 GIL 下 | Rust 二进制 |
| 路由策略 | 只有 round_robin | 8 种 |
| 接口 | `/v1/completions`、`/v1/chat/completions`、`/healthcheck` | 完整的 OpenAI 兼容接口集合 |
| 容错 | 无重试、熔断、健康检查;出错直接抛异常 | 有(重试可关) |
| 限流/排队 | 无,连接数和超时都不限 | 有 |
| 观测/服务发现 | 无 / 写死 host:port | Prometheus / K8s 自动发现 |
| 请求处理 | 发给 P 前删掉 `min_tokens`、`stream_options`,发给 D 时补回 | 内部处理 |
| 传输 id | 自己生成 `transfer_id` 带给 P 和 D | 未验证 |

选用:读代码理解协议、做演示用 toy;做性能测量用 vllm-router(toy 在高 QPS、长 prompt 下每个请求都要在 Python 里解析并重新序列化请求体,可能自己成为瓶颈)。toy 自身的额外开销没有测过。

## 8. 相关链接

| 内容 | 链接 |
|---|---|
| 官方仓库 | https://github.com/vllm-project/router |
| 发布博客 | https://vllm.ai/blog/2025-12-13-vllm-router-release |
| 路由器开销压测 PR #290 | https://github.com/vllm-project/router/pull/290 |
| PyPI(`pip install vllm-router`) | https://pypi.org/project/vllm-router/ |
| 上游:SGLang model gateway | https://github.com/sgl-project/sglang/tree/main/sgl-model-gateway |
| vLLM 文档:disaggregated serving 示例 | https://docs.vllm.ai/en/stable/examples/disaggregated/disaggregated_serving/ |
| vLLM 文档:NixlConnector 使用说明 | https://docs.vllm.ai/en/stable/features/nixl_connector_usage/ |
| NVIDIA srt-slurm:用 vllm-router 做 PD | https://nvidia.github.io/srt-slurm/vllm-router/ |
| 博客对比项:llm-d | https://github.com/llm-d/llm-d |

说明:博客没有给出路由器专属的文档站、PD 指南或 K8s 服务发现文档的链接,这部分以仓库 README 和 `--help` 为准;PyPI 页面未能读取最新版本号。
