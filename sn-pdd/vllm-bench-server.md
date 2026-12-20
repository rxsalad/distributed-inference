# vllm bench serve 简介

> 版本:vLLM v0.35.0 自带的在线压测工具,命令 `vllm bench serve`。
> 依据:参数含义来自本环境的 `vllm bench serve --help`,计时与统计口径对照了 Pod 里的源码 `vllm/benchmarks/serve.py`,输出字段来自我们之前脚本实际读过的结果文件。没有核实的地方在文中标明。

## 1. 一句话

向一个**已经在运行的** OpenAI 兼容服务(这里是 vLLM)发送请求、流式接收响应,在客户端测量延迟和吞吐。它不启动模型,只做"造请求 → 发请求 → 计时 → 汇总"。

## 2. 主要功能

| 功能 | 说明 |
|---|---|
| 数据集 | `random`(随机 token,指定输入/输出长度,默认)、`sharegpt`、`burstgpt`、`prefix_repetition`、`timed_trace`(按时间戳回放)、多模态等 |
| 到达模式 | 开环:`--request-rate` 给定 QPS(泊松到达,`--burstiness` 调突发度);闭环:`--max-concurrency` 限制同时在飞请求数 |
| 流式计时 | 逐请求记录 TTFT、token 间隔(ITL)、端到端时延、输入输出 token 数 |
| 汇总指标 | 请求/s、token/s 吞吐,TTFT / TPOT / ITL 的均值、中位数、指定分位数 |
| goodput | `--goodput ttft:… tpot:… e2el:…`(毫秒),统计同时满足 SLO 的请求比例 |
| 逐请求明细 | `--save-result --save-detailed` 把每个请求的结果存入 JSON |
| 预热 | `--num-warmups N`:主测试前先发 N 个预热请求,不计入统计 |
| 探针请求 | `--probe-request-rate`:并行发单 token 探针,单独报告其延迟,看主负载对无关请求的拖慢 |
| 其他 | `--plot-timeline` 生成请求时间线 HTML;`--ramp-up-*` 让请求速率随时间爬坡 |

## 3. 工作原理

1. **造请求**:按 `--dataset-name` 生成 `--num-prompts` 个请求。`random` 数据集用客户端分词器生成指定长度的**文本**发给服务端(不是 token id),服务端要再分词一次,TTFT 里含这份分词耗时(8K 文本约 140 ms,此前实测)。
2. **发请求**:由 `--request-rate` 和 `--max-concurrency` 决定请求怎么进入系统,见 §4。
3. **计时**:用流式响应记录首个 token 的到达时间、后续各 token 的到达间隔、最后一个 token 的时间。
4. **汇总**:全部请求结束后统一计算并打印;加 `--save-result` 时写 JSON。

**指标定义**(已对照源码):
- TTFT = 首 token 到达时间 − 请求真正发出的时间。
- TPOT = (端到端时延 − TTFT) ÷ (输出 token 数 − 1)。输出 token 数 ≤ 1 的请求不计入 TPOT 的统计(goodput 里按 0 处理)。
- ITL = 相邻两个 token 的间隔,汇总时把所有请求的 ITL 合在一起算分位数。
- 输出 token 数:优先用服务端返回的值;没有时才用客户端分词器数,可能略有偏差。

## 4. 到达模式:开环与闭环

两个参数控制请求怎么进入系统:`--request-rate`(发起速率)和 `--max-concurrency`(同时在飞请求数上限)。

| 设置 | 模式 | 行为 |
|---|---|---|
| 只设 `--request-rate R` | **开环** | 请求按速率 R 到达(泊松),与服务端处理快慢无关;在飞数不受限,约等于 R × 平均时延 |
| `--request-rate inf`(默认)+ `--max-concurrency c` | **闭环** | 所有请求 0 时刻"到达",但同时只放 c 个出去,一个完成立即放下一个,始终保持 c 个在飞 |
| 同时设 R 和 c | 开环加并发上限 | 按 R 到达,在飞数超过 c 时,多出的请求在**客户端**排队等空位,实际发送速率可能低于 R |
| 都不设 | 全部一次性发出 | 所有请求 0 时刻同时发出,在飞数 = `--num-prompts`,一般不用 |

### 4.1 开环与闭环对比

| 对比项 | 开环 | 闭环 |
|---|---|---|
| 控制的量 | 每秒到达多少请求(QPS) | 同时有多少请求在处理 |
| 主要关注 | **系统**:在给定压力下的吞吐饱和点、瓶颈、KV 与队列状态 | **用户**:到达率下的延迟体验,SLA 下的最大 QPS 与 goodput |
| 请求到达与服务端快慢 | 无关,服务端慢了请求照样来 | 相关,一个完成才发下一个 |
| 更像什么 | 真实线上流量(用户独立到达) | 固定数量的客户端循环调用;网关限制了并发 |
| 在飞请求数 | 由系统决定 | 固定为 c |
| 过载时 | 队列无限增长,延迟持续变大,**没有稳态** | 吞吐封顶在最大处理能力,**总有稳态** |
| 典型问题 | 这个 QPS 下延迟多少?能扛多大 QPS?SLA 下 goodput 多少? | 并发 c 下吞吐和延迟多少?最大吞吐多少? |
| 典型用途 | 容量规划、SLA 验证、找拐点、聚合与 PD 在同 QPS 下对比 | 测最大吞吐、延迟随并发的变化、机理研究、引擎参数调优对比 |
| 结果稳定性 | QPS 接近容量时波动大;过载后统计值取决于请求总数 | 稳定,可重复 |
| 主要局限 | 难得到稳态值;分位数需要较多请求才测得准 | 会掩盖过载:服务端变慢时客户端自动放缓,延迟看起来仍可接受(协同遗漏),不能回答"能扛多大 QPS" |
| 客户端压力 | 过载时在飞请求越积越多 | 受 c 约束,可控 |

**一个便于记忆的角度:闭环看系统,开环看用户。**
- 闭环把压力固定在 c,看**系统**在这个压力下怎么样:吞吐在哪里饱和、瓶颈是 prefill、decode 还是 KV、排队和抢占何时出现。并发由客户端控制,系统慢了发送自动变慢,系统不会被压垮。
- 开环让请求按 QPS 到达,与系统快慢无关,模拟**用户**的真实到达:系统扛不住时队列无限增长、延迟暴涨,可以回答"SLA 下最多承受多少 QPS"。
- 这只是侧重点,不是绝对分界:闭环同样会记录 TTFT、TPOT,但这些延迟对应的是某个并发,不对应真实到达率,**不能直接当 SLA 结论**。如果真实场景就是"固定数量的用户或 agent,等回复后再发下一条"(内部批处理、固定数量的 agent),闭环反而更贴近用户。

**怎么选**:
- 问"线上来 X QPS 能不能达标":开环(真实流量不会因服务端慢而自动减少)。
- 问"并发 c 下表现如何、最多吐多少":闭环。
- 常配合:先用闭环摸出最大吞吐 T,再用开环在 0.5T、0.8T、1.0T 等 QPS 下看延迟随负载的变化。

### 4.2 客户端排队的计时口径

设了 `--max-concurrency` 时,请求先在客户端排队,拿到空位才真正发出(已对照源码):
- 明细里的 `start_times` 是**真正发出的时刻**;"本应到达"到"真正发出"之间的等待记为 `client_queue_time`(明细字段 `queue_times`)。
- TTFT 和端到端时延**不含**这段客户端排队;另有指标 `e2el_including_client_queue`(端到端加客户端排队,只在同时设了速率和并发上限时才有)。
- 闭环(速率为 inf)时所有请求"到达"时刻相同,`queue_times` 会很大,这是正常的,不代表服务端慢。

## 5. 关键参数

**目标与模型**

| 参数 | 含义 |
|---|---|
| `--host`、`--port` / `--base-url` | 服务地址 |
| `--endpoint` | 接口路径,默认 `/v1/completions` |
| `--backend` | 请求协议,默认 `openai`(另有 `openai-chat`、`vllm` 等) |
| `--model` | 模型名;不给就取服务端 `/v1/models` 的第一个 |
| `--tokenizer`、`--skip-tokenizer-init` | 客户端分词器;跳过可省启动时间,但需要分词的数据集不能用 |

**负载形态(`random` 数据集)**

| 参数 | 含义 |
|---|---|
| `--random-input-len` / `--input-len` | 输入 token 数,默认 1024 |
| `--random-output-len` / `--output-len` | 输出 token 数,默认 128 |
| `--random-range-ratio` | 长度在 `[len×(1−r), len×(1+r)]` 内随机,默认 0,即**定长** |
| `--random-prefix-len` | 请求开头的固定公共前缀长度(测前缀缓存用) |
| `--num-prompts` | 请求总数,默认 1000 |
| `--seed` | 随机种子,默认 0 |
| `--ignore-eos` | 让模型不因结束符提前停止,输出长度才固定为设定值 |

**到达与并发**

| 参数 | 含义 |
|---|---|
| `--request-rate` | 每秒发起的请求数;`inf`(默认)表示一次性全部放出 |
| `--burstiness` | 突发度,1 为泊松,小于 1 更突发,大于 1 更均匀(仅在速率非 inf 时有效) |
| `--max-concurrency` | 同时在飞请求数的上限 |
| `--ramp-up-strategy`、`--ramp-up-start-rps`、`--ramp-up-end-rps` | 请求速率线性或指数爬坡 |

**统计与输出**

| 参数 | 含义 |
|---|---|
| `--percentile-metrics` | 要报告分位数的指标,默认 `ttft,tpot,itl`,可加 `e2el` 等 |
| `--metric-percentiles` | 报告哪些分位,默认只有 `99`;例如 `50,95,99` |
| `--goodput` | SLO,格式 `ttft:2000 tpot:50 e2el:60000`(毫秒) |
| `--save-result` | 保存汇总 JSON |
| `--save-detailed` | 同时保存逐请求明细 |
| `--result-dir`、`--result-filename`、`--label`、`--metadata` | 结果文件位置、命名与备注 |
| `--num-warmups` | 预热请求数,在主测试之前单独发送,**不计入汇总和明细**;重发第一个请求(长度相同),用唯一的 cache_salt,不预热前缀缓存;受 `--max-concurrency` 限制 |
| `--ready-check-timeout-sec` | 开始前等待服务就绪的最长时间,默认不检查 |
| `--disable-tqdm` | 关闭进度条 |

**请求体附加参数**:`--extra-body '{"..."}'` 追加到每个请求体;`--temperature`、`--top-p`、`--top-k` 等采样参数(仅在 openai 类后端生效)。

## 6. 输出

**终端汇总**:成功请求数、总时长、总输入/输出 token 数、请求吞吐、输出 token 吞吐、峰值输出吞吐、峰值并发、总 token 吞吐,以及 TTFT / TPOT / ITL 的均值、中位数和所选分位数。

**JSON 汇总**:`request_throughput`、`output_throughput`、`total_token_throughput`、各指标的 `mean_*_ms`、`median_*_ms`、`p99_*_ms` 等;另有 `max_concurrent_requests`、`max_output_tokens_per_s`。

**逐请求明细**(`--save-detailed`):

| 字段 | 含义 |
|---|---|
| `ttfts` | 每个请求的 TTFT |
| `latencies` | 每个请求的端到端时延 |
| `itls` | 每个请求的 token 间隔列表 |
| `input_lens`、`output_lens` | 实际输入、输出 token 数 |
| `start_times` | 每个请求真正发出的时刻 |
| `queue_times` | 客户端排队等空位的时间 |
| `errors` | 出错信息,成功为空 |
| `generated_texts` | 生成的文本(很占空间,保存后可删) |

有了明细,TTFT、TPOT、端到端的任意分位数、吞吐、按发送时间切窗口(排除闭环的第一波与收尾),都可以离线自己算。

## 7. 示例

闭环、并发 64、8K 输入、128 输出:

```bash
vllm bench serve --host pdd-router --port 8000 --model Qwen/Qwen3-32B \
  --dataset-name random --random-input-len 8192 --random-output-len 128 \
  --ignore-eos --seed 0 \
  --request-rate inf --max-concurrency 64 --num-prompts 256 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --save-result --save-detailed --result-dir /root/bench/lab1 --result-filename A_c64.json
```

开环、2 req/s、泊松到达:

```bash
vllm bench serve --host pdd-router --port 8000 --model Qwen/Qwen3-32B \
  --dataset-name random --random-input-len 1024 --random-output-len 4096 \
  --ignore-eos --request-rate 2 --num-prompts 600 \
  --save-result --save-detailed --result-dir /root/bench/lab1 --result-filename B_r2.json
```

## 8. 注意事项与局限

- **发的是文本**:服务端会分词,TTFT 含分词耗时;输入长度由客户端分词器保证,与服务端计数基本一致但不保证逐 token 相同。
- **主测试内没有"稳态/收尾"过滤**:`--num-warmups` 的请求不统计,但主测试的 `--num-prompts` 个请求**全部**计入汇总。闭环时第一波 c 个请求同时发出、TTFT 偏高,最后一批请求在并发下降时完成、延迟偏小,这两段要靠明细里的 `start_times` 离线排除(多发几个请求当收尾)。
- **没有单点时间上限**:跑完 `--num-prompts` 才写结果;中途被杀,数据全丢,只能靠 `--num-prompts` 提前估算时长。
- **开环过载没有稳态**:延迟随时间持续变大,汇总的均值和分位数取决于请求总数,不能当稳态值。
- **没有服务端状态**:running、waiting、KV 使用率、抢占数要另外采集 vLLM 的 `/metrics`。
- **客户端要有足够 CPU**:高并发流式接收吃 CPU,客户端成为瓶颈时延迟会偏大。
- **默认只报告 p99**:需要 p50、p95 要加 `--metric-percentiles`。

## 9. 相关链接

- 参数以 `vllm bench serve --help` 为准(`--help=all` 可看全部数据集的参数)。
- goodput 的定义来自 DistServe:论文 https://arxiv.org/pdf/2401.09670 ,博客 https://hao-ai-lab.github.io/blogs/distserve
