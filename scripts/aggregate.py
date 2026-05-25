#!/usr/bin/env python3
"""Aggregate all offline measurements into one CSV."""
import re, csv, os, glob

ROW_RE = re.compile(r'Total time in (FC|BN|Conv) Offline = ([\d.]+) seconds.|^\s*(FC|BN|Conv) Offline data sent = ([\d.]+) MiB')

def parse_log(path):
    out = {}
    try:
        with open(path) as f:
            txt = f.read()
    except FileNotFoundError:
        return None
    for comp in ('FC','BN','Conv'):
        m = re.search(rf'Total time in {comp} Offline = ([\d.]+) seconds', txt)
        if m: out[f'{comp.lower()}_t_s'] = float(m.group(1))
        m = re.search(rf'{comp} Offline data sent = ([\d.]+) MiB', txt)
        if m: out[f'{comp.lower()}_c_MiB'] = float(m.group(1))
    return out

# Source mapping: (label, simd, c_log, s_log, wall_s_or_None)
runs = [
    ('lan_canon_full_simd', 'on', 
     '/root/full_rerun_breakdown/logs/offline_v4_client.log',
     '/root/full_rerun_breakdown/logs/offline_v4_server.log',
     None),  # wall not stored; use max(client_total, server_total)
    ('lan_run1_hexldq_off', 'off',
     '/tmp/r50_t_client.log', '/tmp/r50_t_server.log', 113.391),
    ('lan_run2_hexldq_off', 'off',
     '/tmp/r50_lan2_c.log', '/tmp/r50_lan2_s.log', 113.443),
    ('wan1_hexldq_off', 'off',
     '/tmp/r50_wan1_c.log', '/tmp/r50_wan1_s.log', 247.667),
    ('wan2_hexldq_off', 'off',
     '/tmp/r50_wan2_c.log', '/tmp/r50_wan2_s.log', 258.538),
    ('wan3_hexldq_off', 'off',
     '/tmp/r50_wan3_c.log', '/tmp/r50_wan3_s.log', None),
]

print(f"{'label':28s} {'simd':4s} {'wall_s':>8s} {'fc_max':>7s} {'bn_max':>7s} {'conv_max':>9s} {'comm_MiB':>10s}")
records = []
for label, simd, c, s, wall in runs:
    cd = parse_log(c)
    sd = parse_log(s)
    if cd is None or sd is None:
        print(f"{label:28s} {simd:4s} (log missing)")
        continue
    fc_max = max(cd.get('fc_t_s',0), sd.get('fc_t_s',0))
    bn_max = max(cd.get('bn_t_s',0), sd.get('bn_t_s',0))
    conv_max = max(cd.get('conv_t_s',0), sd.get('conv_t_s',0))
    comm = (cd.get('fc_c_MiB',0)+cd.get('bn_c_MiB',0)+cd.get('conv_c_MiB',0)
          + sd.get('fc_c_MiB',0)+sd.get('bn_c_MiB',0)+sd.get('conv_c_MiB',0))
    sum_max = fc_max + bn_max + conv_max
    w = wall if wall is not None else sum_max
    print(f"{label:28s} {simd:4s} {w:8.2f} {fc_max:7.3f} {bn_max:7.3f} {conv_max:9.3f} {comm:10.3f}")
    records.append({'label':label,'simd':simd,'wall_s':w,
                    'fc_max_s':fc_max,'bn_max_s':bn_max,'conv_max_s':conv_max,
                    'comm_total_MiB':comm,
                    'fc_client_s':cd.get('fc_t_s',0),'fc_server_s':sd.get('fc_t_s',0),
                    'bn_client_s':cd.get('bn_t_s',0),'bn_server_s':sd.get('bn_t_s',0),
                    'conv_client_s':cd.get('conv_t_s',0),'conv_server_s':sd.get('conv_t_s',0),
                    'fc_client_MiB':cd.get('fc_c_MiB',0),'fc_server_MiB':sd.get('fc_c_MiB',0),
                    'bn_client_MiB':cd.get('bn_c_MiB',0),'bn_server_MiB':sd.get('bn_c_MiB',0),
                    'conv_client_MiB':cd.get('conv_c_MiB',0),'conv_server_MiB':sd.get('conv_c_MiB',0)})

out = '/root/marmot_offline_measurements.csv'
with open(out,'w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(records[0].keys()) if records else [])
    w.writeheader()
    w.writerows(records)
print(f"\nWrote {out}")
