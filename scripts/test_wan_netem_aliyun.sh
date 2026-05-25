#!/usr/bin/env bash
set -euo pipefail

DEV=lo
DELAY=${1:-25ms}
RATE=${2:-100mbit}

cleanup() {
  tc qdisc del dev "$DEV" root 2>/dev/null || true
}
trap cleanup EXIT

echo "before:"
tc qdisc show dev "$DEV"
ping -c 5 -q 127.0.0.1

cleanup
tc qdisc add dev "$DEV" root netem delay "$DELAY" rate "$RATE"

echo "after_add:"
tc qdisc show dev "$DEV"
ping -c 5 -q 127.0.0.1

python3 - <<'PY'
import socket, threading, time
HOST='127.0.0.1'
PORT=39002
N=16*1024*1024
ready=threading.Event()

def server():
    s=socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, PORT))
    s.listen(1)
    ready.set()
    c, _ = s.accept()
    rec = 0
    while rec < N:
        data = c.recv(1024 * 1024)
        if not data:
            break
        rec += len(data)
    c.close()
    s.close()

th = threading.Thread(target=server)
th.start()
ready.wait()
c = socket.socket()
c.connect((HOST, PORT))
buf = b'x' * 65536
t0 = time.time()
sent = 0
while sent < N:
    c.sendall(buf)
    sent += len(buf)
c.close()
th.join()
dt = time.time() - t0
print(f'netem_loopback_send {N/1024/1024:.1f} MiB in {dt:.3f}s = {N*8/dt/1e6:.1f} Mbit/s')
PY

echo "after_cleanup:"
cleanup
tc qdisc show dev "$DEV"
ping -c 3 -q 127.0.0.1
