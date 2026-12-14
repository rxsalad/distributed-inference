#!/usr/bin/env bash
# 补测驱动：等 DCP extra 完成 → 同步结果 → 切换 DPA 服务 → 跑 DPA extra → 同步结果
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
LOG=results/extra_driver.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "=== driver start ==="

# 1) 等 DCP extra 结束（最多 3 小时）
log "waiting for DCP extra to finish"
for i in $(seq 1 1080); do
  if kubectl exec bench -- grep -q "=== dcp EXTRA DONE" /root/bench/dcp_extra.log 2>/dev/null; then
    log "DCP extra DONE"
    break
  fi
  if ! kubectl exec bench -- pgrep -f "run_extra.sh dcp" >/dev/null 2>&1; then
    if kubectl exec bench -- grep -q "=== dcp EXTRA DONE" /root/bench/dcp_extra.log 2>/dev/null; then
      log "DCP extra DONE (process gone)"
      break
    else
      log "WARNING: dcp extra process gone but no DONE marker — check dcp_extra.log"
      break
    fi
  fi
  sleep 10
done

# 2) 同步 DCP 结果
log "copying dcp results"
kubectl exec bench -- tar -C /root/bench -cf - dcp | tar -C results -xf -
log "dcp results copied"

# 3) 停服务，确认 GPU 释放
log "stopping vllm serve"
kubectl exec server-0 -- pkill -f "vllm serve" || true
sleep 30
kubectl exec server-0 -- nvidia-smi --query-gpu=index,memory.used --format=csv | tee -a "$LOG"

# 4) 启动 DPA
log "starting DPA server"
kubectl exec server-0 -- bash -c 'nohup vllm serve deepseek-ai/DeepSeek-V3 \
  --trust-remote-code --data-parallel-size 8 --enable-expert-parallel \
  --max-model-len 131072 --gpu-memory-utilization 0.92 \
  --max-num-batched-tokens 16384 --max-num-seqs 1024 --no-enable-prefix-caching \
  > /root/vllm-dpa.log 2>&1 & echo started'

# 5) 等就绪（最多 20 分钟）
log "waiting for DPA ready"
ready=0
for i in $(seq 1 120); do
  if kubectl exec server-0 -- grep -q "Application startup complete" /root/vllm-dpa.log 2>/dev/null; then
    ready=1; log "DPA ready"
    break
  fi
  sleep 10
done
if [ "$ready" != 1 ]; then
  log "ERROR: DPA not ready after 20 min, tail of log:"
  kubectl exec server-0 -- tail -30 /root/vllm-dpa.log | tee -a "$LOG"
  log "=== driver ABORT ==="
  exit 1
fi

# 6) 跑 DPA extra（前台等它结束）
log "starting DPA extra run"
kubectl exec bench -- bash -c 'nohup /root/run_extra.sh dpa > /dev/null 2>&1 & echo launched'
for i in $(seq 1 1440); do  # 最多 4 小时
  if kubectl exec bench -- grep -q "=== dpa EXTRA DONE" /root/bench/dpa_extra.log 2>/dev/null; then
    log "DPA extra DONE"
    break
  fi
  if ! kubectl exec bench -- pgrep -f "run_extra.sh dpa" >/dev/null 2>&1; then
    log "WARNING: dpa extra process gone — checking marker"
    kubectl exec bench -- grep -q "=== dpa EXTRA DONE" /root/bench/dpa_extra.log 2>/dev/null && log "DPA extra DONE" || log "ERROR: dpa extra exited without DONE marker"
    break
  fi
  sleep 10
done

# 7) 同步 DPA 结果与启动日志
log "copying dpa results"
kubectl exec bench -- tar -C /root/bench -cf - dpa | tar -C results -xf -
kubectl exec server-0 -- cat /root/vllm-dpa.log > results/dpa/startup.log
log "dpa results copied"

log "=== driver DONE ==="
