#!/bin/bash
# 查看 pdd-0 内 vLLM 的状态:进程、GPU 占用、各实例健康与关键指标;若有 router 再显示其后端。
# 用法: kubectl exec pdd-0 -- bash /root/lab1/pdd-status.sh
# 说明: 旧版假设 8000 端口是 router,lab1 里 8000 是 vLLM 本身,所以改成按进程实际监听的端口检查。
set -u

echo "=== vllm 进程 ==="
if pgrep -f "vllm serve" >/dev/null; then
  # grep -v 去掉 pgrep 自己和 bash -c 包装进程;sed 去掉 PD 实验才有的长参数 kv-transfer-config
  pgrep -af "vllm serve" | grep -v "pgrep\|bash -c" | sed 's/ --kv-transfer-config.*//'
else
  echo "(无)"
fi

echo "=== GPU ==="
# 每张卡已用显存(MiB);0 表示空闲
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

echo "=== 实例健康与指标 ==="
# 从进程命令行里取出每个实例的 --port
PORTS=$(pgrep -af "vllm serve" | grep -v "pgrep\|bash -c" | grep -o -- '--port [0-9]*' | awk '{print $2}' | sort -un)
if [ -z "$PORTS" ]; then
  echo "(无实例)"
fi
for p in $PORTS; do
  if curl -sf "http://127.0.0.1:$p/health" >/dev/null; then
    M=$(curl -s "http://127.0.0.1:$p/metrics")
    # val NAME:把同名指标(可能有多行)的数值求和
    val() { echo "$M" | grep -E "^$1(\{[^}]*\})? " | awk '{s+=$NF} END {printf "%g", s}'; }
    kv=$(echo "$M" | grep -E "^vllm:kv_cache_usage_perc(\{[^}]*\})? " | awk '{print $NF}' | head -1)
    # running:运行中请求;waiting:排队请求;kv_usage:KV 使用率(1=100%);preemptions:累计抢占数
    echo "  :$p OK  running=$(val vllm:num_requests_running) waiting=$(val vllm:num_requests_waiting) kv_usage=${kv:-?} preemptions=$(val vllm:num_preemptions_total)"
  else
    echo "  :$p DOWN"
  fi
done

echo "=== Router ==="
# 排除僵尸进程(<defunct>:已退出但未被回收,pgrep 仍会匹配)
if ps -eo stat=,comm= | awk '$2=="vllm::router" && $1 !~ /^Z/ {f=1} END {exit !f}'; then
  # 只有真有 router 在跑才查 /workers;用 .get 避免返回里没有 workers 字段时抛 KeyError
  curl -s "http://127.0.0.1:8000/workers" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    for w in d.get('workers', []):
        print('  %-8s %-24s healthy=%s load=%s' % (w.get('worker_type'), w.get('url'), w.get('is_healthy'), w.get('load')))
except Exception as e:
    print('  (读取 router 后端失败: %s)' % e)
"
else
  echo "(router 未运行)"
fi
