#!/bin/bash
# 停止基座 Pod 内全部 vLLM 进程(及 router),等待 GPU 显存释放后退出。
# 每次换配置前先跑它,确保上一个实例已停、GPU 显存已释放。
set -u

# router 进程会把自己改名为 vllm::router,按原命令行匹配不到,须按进程名杀
pkill -x "vllm::router" 2>/dev/null || true
pkill -f vllm_router.launch_router 2>/dev/null || true
pkill -f "vllm serve" 2>/dev/null || true
echo "[$(date +%T)] stopping, waiting GPU release ..."

for i in $(seq 1 60); do
  sleep 5
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
  echo "[$(date +%T)] gpu_used_total=${USED} MiB"
  if [ "$USED" -lt 1000 ]; then
    echo "PDD_DOWN"
    exit 0
  fi
done
echo "FATAL: GPU 显存 300s 内未释放,检查 /root/vllm-{p,d}N.log"
exit 1
