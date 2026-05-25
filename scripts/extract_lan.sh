#!/usr/bin/env bash
SRC_C=/root/full_rerun_breakdown/logs/offline_v4_client.log
SRC_S=/root/full_rerun_breakdown/logs/offline_v4_server.log
OUT=/root/marmot_offline_lan.csv
echo "party,component,time_s,comm_MiB" > $OUT
# Client
echo "client,FC,$(grep "Total time in FC Offline" $SRC_C | awk '{print $7}'),$(grep "FC Offline data sent" $SRC_C | awk '{print $6}')" >> $OUT
echo "client,BN,$(grep "Total time in BN Offline" $SRC_C | awk '{print $7}'),$(grep "BN Offline data sent" $SRC_C | awk '{print $6}')" >> $OUT
echo "client,Conv,$(grep "Total time in Conv Offline" $SRC_C | awk '{print $7}'),$(grep "Conv Offline data sent" $SRC_C | awk '{print $6}')" >> $OUT
# Server
echo "server,FC,$(grep "Total time in FC Offline" $SRC_S | awk '{print $7}'),$(grep "FC Offline data sent" $SRC_S | awk '{print $6}')" >> $OUT
echo "server,BN,$(grep "Total time in BN Offline" $SRC_S | awk '{print $7}'),$(grep "BN Offline data sent" $SRC_S | awk '{print $6}')" >> $OUT
echo "server,Conv,$(grep "Total time in Conv Offline" $SRC_S | awk '{print $7}'),$(grep "Conv Offline data sent" $SRC_S | awk '{print $6}')" >> $OUT
cat $OUT
