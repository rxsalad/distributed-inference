#!/usr/bin/env bash
# 补测（第三层）：把 KV 压力推到 DCP / DPA 装满。每个点请求数 = 2 × 并发。
# 跑在 bench Pod 内，建议后台执行：
#   kubectl exec bench -- bash -c 'nohup /root/run_extra.sh tp8 > /dev/null 2>&1 &'
# 用法: ./run_extra.sh <tp8|dcp|dpa>
# 顺序由短到长（gen → doc → long），某个场景失败不阻断后续。结果追加到原来的 summary.csv。
set -uo pipefail
SCHEME=${1:?用法: run_extra.sh <tp8|dcp|dpa>}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=${RESULT_ROOT:-/root/bench}
mkdir -p "$ROOT"
LOG="$ROOT/${SCHEME}_extra.log"
export MULT=2
{
  echo "=== $SCHEME extra start $(date) ==="
  echo "--- [$SCHEME] gen 512 1024 $(date '+%H:%M:%S') ---";  "$HERE/bench.sh" "$SCHEME" gen  512 1024 || echo "!!! gen 有失败的点"
  echo "--- [$SCHEME] doc 384 576 $(date '+%H:%M:%S') ---";   "$HERE/bench.sh" "$SCHEME" doc  384 576  || echo "!!! doc 有失败的点"
  echo "--- [$SCHEME] long 128 192 $(date '+%H:%M:%S') ---";  "$HERE/bench.sh" "$SCHEME" long 128 192  || echo "!!! long 有失败的点"
  echo "=== $SCHEME EXTRA DONE $(date) ==="
} >> "$LOG" 2>&1
