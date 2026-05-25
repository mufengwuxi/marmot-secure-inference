#!/usr/bin/env bash
set -euo pipefail

DEV=lo
DELAY=${1:-25ms}
RATE=${2:-100mbit}

cleanup() {
  tc qdisc del dev "$DEV" root 2>/dev/null || true
}
trap cleanup EXIT

cleanup
tc qdisc add dev "$DEV" root netem delay "$DELAY" rate "$RATE"
echo "netem:"
tc qdisc show dev "$DEV"

bash /root/smoke_migration_aliyun.sh

echo "cleanup:"
cleanup
tc qdisc show dev "$DEV"
