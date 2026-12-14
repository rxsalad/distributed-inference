#!/usr/bin/env bash
# 把一种方案的第一层单请求测试和第二层四个场景依次跑完；单个场景失败不阻断后续。
# 跑在 bench Pod 内，建议后台执行：
#   kubectl exec bench -- bash -c 'nohup /root/run_scheme.sh tp8 > /dev/null 2>&1 &'
#
# 用法: ./run_scheme.sh <tp8|dcp|dpa> [场景...]    默认：single chat doc long gen
set -uo pipefail

SCHEME=${1:?用法: run_scheme.sh <tp8|dcp|dpa> [场景...]}
shift
SCENS=${*:-single chat doc long gen}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=${RESULT_ROOT:-/root/bench}
mkdir -p "$ROOT"
LOG="$ROOT/${SCHEME}_run.log"

{
  echo "=== $SCHEME start $(date) ==="
  for S in $SCENS; do
    echo "--- [$SCHEME] $S start $(date '+%H:%M:%S') ---"
    "$HERE/bench.sh" "$SCHEME" "$S" || echo "!!! [$SCHEME] $S 有失败的点"
  done
  echo "=== $SCHEME ALL DONE $(date) ==="
} >> "$LOG" 2>&1
