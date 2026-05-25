#!/usr/bin/env python3
"""Final offline-cost analysis: aggregate + amortization."""
import re, csv, math, os

def parse_log(path):
    out = {}
    try:
        with open(path) as f: txt = f.read()
    except FileNotFoundError: return None
    for comp in ('FC','BN','Conv'):
        m = re.search(rf'Total time in {comp} Offline = ([\d.]+) seconds', txt)
        if m: out[f'{comp.lower()}_t_s'] = float(m.group(1))
        m = re.search(rf'{comp} Offline data sent = ([\d.]+) MiB', txt)
        if m: out[f'{comp.lower()}_c_MiB'] = float(m.group(1))
    return out

runs = [
    # (label, network, simd, c_log, s_log, wall_s_or_None)
    ('lan_canon',  'lan',  'on',  '/root/full_rerun_breakdown/logs/offline_v4_client.log',
                                  '/root/full_rerun_breakdown/logs/offline_v4_server.log', None),
    ('lan_run1',   'lan',  'off', '/tmp/r50_t_client.log',     '/tmp/r50_t_server.log',     113.391),
    ('lan_run2',   'lan',  'off', '/tmp/r50_lan2_c.log',       '/tmp/r50_lan2_s.log',       113.443),
    ('wan1_run1',  'wan1', 'off', '/tmp/r50_wan1_c.log',       '/tmp/r50_wan1_s.log',       247.667),
    ('wan2_run1',  'wan2', 'off', '/tmp/r50_wan2_c.log',       '/tmp/r50_wan2_s.log',       258.538),
    ('wan3_run1',  'wan3', 'off', '/tmp/r50_wan3_c.log',       '/tmp/r50_wan3_s.log',       479.485),
]

records = []
for label, net, simd, c, s, wall in runs:
    cd, sd = parse_log(c), parse_log(s)
    if cd is None or sd is None: 
        print(f"[skip] {label} missing log")
        continue
    fc_max = max(cd.get('fc_t_s',0), sd.get('fc_t_s',0))
    bn_max = max(cd.get('bn_t_s',0), sd.get('bn_t_s',0))
    conv_max = max(cd.get('conv_t_s',0), sd.get('conv_t_s',0))
    sum_max = fc_max + bn_max + conv_max
    comm = sum(cd.get(k,0)+sd.get(k,0) for k in ('fc_c_MiB','bn_c_MiB','conv_c_MiB'))
    w = wall if wall is not None else sum_max
    records.append({'label':label,'network':net,'simd':simd,
                    'wall_s':w,'fc_max_s':fc_max,'bn_max_s':bn_max,'conv_max_s':conv_max,
                    'comm_total_MiB':comm,
                    'fc_client_s':cd.get('fc_t_s',0),'fc_server_s':sd.get('fc_t_s',0),
                    'bn_client_s':cd.get('bn_t_s',0),'bn_server_s':sd.get('bn_t_s',0),
                    'conv_client_s':cd.get('conv_t_s',0),'conv_server_s':sd.get('conv_t_s',0),
                    'fc_client_MiB':cd.get('fc_c_MiB',0),'fc_server_MiB':sd.get('fc_c_MiB',0),
                    'bn_client_MiB':cd.get('bn_c_MiB',0),'bn_server_MiB':sd.get('bn_c_MiB',0),
                    'conv_client_MiB':cd.get('conv_c_MiB',0),'conv_server_MiB':sd.get('conv_c_MiB',0)})

# Write raw CSV
out_raw = '/root/marmot_offline_raw.csv'
with open(out_raw,'w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    w.writeheader(); w.writerows(records)
print(f"Wrote {out_raw}\n")

# ---- summary table by network ----
by_net = {}
for r in records:
    by_net.setdefault((r['network'], r['simd']), []).append(r)
print(f"{'net':>5s} {'simd':>4s} {'N':>2s} {'wall_mean_s':>12s} {'wall_min_s':>10s} {'wall_max_s':>10s} {'comm_MiB':>10s}")
for (net, simd), rs in sorted(by_net.items()):
    walls = [r['wall_s'] for r in rs]
    comms = [r['comm_total_MiB'] for r in rs]
    print(f"{net:>5s} {simd:>4s} {len(rs):>2d} "
          f"{sum(walls)/len(walls):>12.3f} {min(walls):>10.3f} {max(walls):>10.3f} "
          f"{sum(comms)/len(comms):>10.3f}")
print()

# ---- SIMD-corrected WAN estimates ----
lan_canon_wall = next(r['wall_s'] for r in records if r['label']=='lan_canon')
lan_slow_walls = [r['wall_s'] for r in records if r['network']=='lan' and r['simd']=='off']
lan_slow_mean = sum(lan_slow_walls)/len(lan_slow_walls)
simd_delta = lan_slow_mean - lan_canon_wall   # off-on compute penalty on this VM
print(f"SIMD off vs on (LAN compute-only proxy): {simd_delta:.2f}s slower with HEXL_DISABLE_AVX512DQ\n")

wan_walls = {}
for net in ('wan1','wan2','wan3'):
    rs = [r['wall_s'] for r in records if r['network']==net and r['simd']=='off']
    wan_walls[net] = sum(rs)/len(rs)

print(f"{'net':>5s} {'offline_wall_asmeasured_s':>26s} {'offline_wall_simdcorrected_s':>30s}")
print(f"{'lan':>5s} {lan_slow_mean:>26.2f} {lan_canon_wall:>30.2f}")
for net in ('wan1','wan2','wan3'):
    raw = wan_walls[net]
    corr = raw - simd_delta
    print(f"{net:>5s} {raw:>26.2f} {corr:>30.2f}")
print()

# ---- Amortization break-even ----
online = {
    'lan':  {'cheetah_s': 51.353, 'marmot_s': 18.902, 'cheetah_c': 1940.710, 'marmot_c': 794.800},
    'wan1': {'cheetah_s': 208.565,'marmot_s': 81.167, 'cheetah_c': 1940.713, 'marmot_c': 794.800},
    'wan2': {'cheetah_s': 230.607,'marmot_s': 96.760, 'cheetah_c': 1940.710, 'marmot_c': 794.800},
    'wan3': {'cheetah_s': 508.368,'marmot_s': 217.352,'cheetah_c': 1940.710, 'marmot_c': 794.800},
}
# Use SIMD-corrected for LAN/WAN to match the online wall-clocks (which were on full-SIMD)
offline_corr = {'lan': lan_canon_wall}
for net in ('wan1','wan2','wan3'):
    offline_corr[net] = wan_walls[net] - simd_delta
offline_comm = 1597.658  # constant

print("Amortization break-even N* (queries at which Marmot net-wins vs Cheetah, including the one-time offline cost):")
print(f"{'net':>5s} {'offline_t_s':>12s} {'dT_s':>8s} {'N*_time':>8s} {'dC_MiB':>10s} {'N*_comm':>9s}")
for net in ('lan','wan1','wan2','wan3'):
    on = online[net]
    off_t = offline_corr[net]
    dT = on['cheetah_s'] - on['marmot_s']
    dC = on['cheetah_c'] - on['marmot_c']
    N_t = math.ceil(off_t / dT) if dT>0 else float('inf')
    N_c = math.ceil(offline_comm / dC) if dC>0 else float('inf')
    print(f"{net:>5s} {off_t:>12.2f} {dT:>8.2f} {N_t:>8d} {dC:>10.2f} {N_c:>9d}")
print()

# ---- Total cost curves (table form) ----
print("Total wall-clock (seconds) for N queries (SIMD-corrected offline):")
print(f"{'N':>3s} | {'net':>5s} | {'cheetah_total':>14s} | {'marmot_total':>14s} | {'diff':>8s}")
for N in (1, 2, 3, 5, 10, 20, 50, 100):
    for net in ('lan','wan2','wan3'):
        ct = N * online[net]['cheetah_s']
        mt = offline_corr[net] + N * online[net]['marmot_s']
        d  = ct - mt
        print(f"{N:>3d} | {net:>5s} | {ct:>14.2f} | {mt:>14.2f} | {d:>+8.2f}")
