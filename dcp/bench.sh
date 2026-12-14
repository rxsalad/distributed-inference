#!/usr/bin/env bash
# TP8 / DCP / DPA 对比实验的压测驱动。跑在 bench Pod 内，经 Service 压 server。
#
# 用法：
#   ./bench.sh <scheme> <scenario> [点...]
#     scheme    ：tp8 | dcp | dpa（只用于结果目录命名，不改变压测行为）
#     scenario  ：single | chat | doc | long | gen
#     点        ：不给则用该场景的默认扫描；single 的"点"是输入长度，其余是并发数
#
# 示例：
#   ./bench.sh tp8 single              # 单请求延迟：输入 1K/8K/32K/100K
#   ./bench.sh dcp chat                # 短对话，并发 4/16/64/256/1024
#   ./bench.sh dpa doc 64 128          # 只补跑指定并发点
#
# 环境变量（均可选）：
#   MULT=             每档请求数 = MULT × 并发；默认 chat 4 / doc 3 / long 2 / gen 2；最少 8 条
#   NUM_PROMPTS=      强制指定每档请求数（覆盖 MULT）
#   SAVE_DETAILED=    1 则保存逐请求明细（单请求场景默认 1，其余默认 0，文件很大）
#   HOST=server PORT=8000 RESULT_ROOT=/root/bench
#   DRY_RUN=1         只打印将要执行的命令，不发请求
#
# 约定：
#   - 输出长度一律固定（--ignore-eos，输出 range-ratio 为 0），三种方案生成相同 token 数
#   - 输入长度按场景给定的 ±比例 随机，固定 seed=0，三种方案吃同一份序列
#   - 吞吐是整档吞吐（含起步与收尾），没有剔除前 10%；需要稳态分析时用 SAVE_DETAILED=1 的明细
set -uo pipefail

SCHEME=${1:?用法: bench.sh <tp8|dcp|dpa> <single|chat|doc|long|gen> [点...]}
SCEN=${2:?用法: bench.sh <tp8|dcp|dpa> <single|chat|doc|long|gen> [点...]}
shift 2

case "$SCHEME" in tp8|dcp|dpa) ;; *) echo "scheme 须为 tp8|dcp|dpa" >&2; exit 2 ;; esac

MODEL=deepseek-ai/DeepSeek-V3
HOST=${HOST:-server}
PORT=${PORT:-8000}
RESULT_ROOT=${RESULT_ROOT:-/root/bench}
SEED=0
WARMUPS=2
DETAILED=${SAVE_DETAILED:-0}

# 场景表：IN=输入均值(token)  OUT=输出长度(token)  IN_RR=输入长度浮动比例
#   long 用 0.25：100K×1.25=125K，加 1K 输出共 126K，不超过 max-model-len 131072
#   （±50% 会到 150K，超限请求会失败）
case "$SCEN" in
  single) IN=0;      OUT=256;  IN_RR=0;    SWEEP="1024 32768 100000"; MODE=len;  DEF_MULT=1; DETAILED=${SAVE_DETAILED:-1} ;;
  chat)   IN=1024;   OUT=512;  IN_RR=0.5;  SWEEP="16 256 1024";       MODE=conc; DEF_MULT=4 ;;
  doc)    IN=32768;  OUT=512;  IN_RR=0.5;  SWEEP="8 32 96";           MODE=conc; DEF_MULT=3 ;;
  long)   IN=100000; OUT=1024; IN_RR=0.25; SWEEP="2 16 48";           MODE=conc; DEF_MULT=2 ;;
  gen)    IN=1024;   OUT=4096; IN_RR=0.5;  SWEEP="64 256";            MODE=conc; DEF_MULT=2 ;;
  *) echo "scenario 须为 single|chat|doc|long|gen" >&2; exit 2 ;;
esac
MULT=${MULT:-$DEF_MULT}
POINTS=${*:-$SWEEP}

RESULT_DIR="$RESULT_ROOT/$SCHEME/$SCEN"
SUMMARY="$RESULT_DIR/summary.csv"
mkdir -p "$RESULT_DIR"
[ -f "$SUMMARY" ] || echo "scenario,point,completed,failed,duration_s,req_s,output_tok_s,ttft_p50_s,ttft_p99_s,tpot_p50_ms,tpot_p99_ms,itl_p99_ms,kv_mean_peak,kv_max_peak,kv_engines" > "$SUMMARY"

if [ -z "${DRY_RUN:-}" ]; then
  if ! curl -sf "http://$HOST:$PORT/health" >/dev/null; then
    echo "服务未就绪：http://$HOST:$PORT/health 不通。请先启动 vLLM 并等待 startup complete。" >&2
    exit 1
  fi
fi

# 按一次采样把所有引擎的 KV 使用率各记一行："时间戳 值 指标名{标签}"。
# TP8/DCP 只有 1 个引擎；DPA 理应有 8 个，若只看到 1 个说明 /metrics 没覆盖全部 rank。
kv_sampler() {
  while true; do
    curl -s "http://$HOST:$PORT/metrics" 2>/dev/null \
      | awk -v t="$(date +%s)" '/^vllm:kv_cache_usage_perc/ {print t, $NF, $1}'
    sleep 2
  done
}

run_point() {  # $1 = 点（single: 输入长度；其余: 并发数）
  local P=$1 TAG CONC IN_LEN RR N
  if [ "$MODE" = "len" ]; then
    TAG="in${P}"; CONC=1; IN_LEN=$P; N=5
  else
    TAG="c${P}"; CONC=$P; IN_LEN=$IN; N=$((MULT * P)); [ "$N" -lt 8 ] && N=8
  fi
  [ -n "${NUM_PROMPTS:-}" ] && N=$NUM_PROMPTS
  RR="{\"input\":${IN_RR},\"output\":0}"

  local CMD=(vllm bench serve --model "$MODEL"
    --host "$HOST" --port "$PORT" --endpoint /v1/completions
    --dataset-name random
    --random-input-len "$IN_LEN" --random-output-len "$OUT"
    --random-range-ratio "$RR"
    --ignore-eos
    --num-prompts "$N" --num-warmups "$WARMUPS" --seed "$SEED"
    --max-concurrency "$CONC" --request-rate inf
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,99
    --save-result --result-dir "$RESULT_DIR" --result-filename "${TAG}.json")
  [ "$DETAILED" = "1" ] && CMD+=(--save-detailed)

  echo "== [$SCHEME/$SCEN] ${TAG} prompts=$N conc=$CONC in=${IN_LEN}±${IN_RR} out=$OUT  $(date '+%H:%M:%S') =="
  if [ -n "${DRY_RUN:-}" ]; then echo "DRY_RUN: ${CMD[*]}"; return 0; fi

  kv_sampler > "$RESULT_DIR/${TAG}.kv" &
  local KV_PID=$!

  "${CMD[@]}" 2>&1 | tee "$RESULT_DIR/${TAG}.raw.log"
  local RC=${PIPESTATUS[0]}

  kill "$KV_PID" 2>/dev/null || true
  wait "$KV_PID" 2>/dev/null || true

  if [ "$RC" -ne 0 ] || [ ! -f "$RESULT_DIR/${TAG}.json" ]; then
    echo "!!! [$SCHEME/$SCEN] ${TAG} 失败（退出码 ${RC}），不写入 summary" >&2
    return 1
  fi

  python3 -I - "$RESULT_DIR/${TAG}.json" "$RESULT_DIR/${TAG}.kv" "$SCEN" "$P" >> "$SUMMARY" <<'PYEOF'
import collections, json, sys

res_json, kv_file, scen, point = sys.argv[1:5]
r = json.load(open(res_json))

def get(key, scale=1.0, nd=1):
    v = r.get(key)
    return "NA" if v is None else round(v * scale, nd)

# KV：同一时刻的各引擎取平均与最大，再对时间取峰值
by_t = collections.defaultdict(list)
try:
    for line in open(kv_file):
        p = line.split()
        if len(p) >= 2:
            try:
                by_t[p[0]].append(float(p[1]))
            except ValueError:
                pass
except OSError:
    pass
mean_peak = max((sum(v) / len(v) for v in by_t.values()), default=None)
max_peak = max((max(v) for v in by_t.values()), default=None)
engines = max((len(v) for v in by_t.values()), default=0)
fmt = lambda x: "NA" if x is None else round(x, 4)

row = [
    scen, point, r.get("completed", "NA"), r.get("failed", "NA"),
    get("duration"), get("request_throughput", nd=3), get("output_throughput"),
    get("p50_ttft_ms", 1 / 1000, 3), get("p99_ttft_ms", 1 / 1000, 3),
    get("p50_tpot_ms"), get("p99_tpot_ms"), get("p99_itl_ms"),
    fmt(mean_peak), fmt(max_peak), engines,
]
print(",".join(str(x) for x in row))
PYEOF
  echo "  → 已追加到 $SUMMARY"
}

FAILED=0
for P in $POINTS; do
  run_point "$P" || FAILED=$((FAILED + 1))
done

echo "== [$SCHEME/$SCEN] 完成: ${POINTS}（失败 ${FAILED} 个点）=="
column -s, -t "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
[ "$FAILED" -eq 0 ]
