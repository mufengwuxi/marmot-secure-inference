#!/bin/bash
# wait for build to finish, then dump status
echo "=== waiting for build_all.sh to complete ==="
while pgrep -f "bash /root/build_all.sh" > /dev/null; do
  sleep 15
done
echo "=== build script done ==="
echo ""
echo "=== build_all.log tail (last 60) ==="
tail -60 /root/build_all.log
echo ""
echo "=== final binary check ==="
for B in \
  /root/OpenCheetah-main/build/bin/resnet50-SCI_HE \
  /root/heliks_probe/HELiKs/SCI/build_main/bin/resnet50-HE \
  /root/heliks_probe/HELiKs/SCI/build_main/bin/conv-HE \
  /root/heliks_probe/HELiKs/SCI/build_main/bin/resnet50-OT; do
  if [ -x "$B" ]; then
    ls -lh "$B"
  else
    echo "MISSING: $B"
  fi
done
