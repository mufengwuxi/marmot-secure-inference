#!/usr/bin/env python3
import math, csv, sys

# === Online (existing measurements, full-SIMD hardware) ===
# From paper_network_summary_no_val2.csv (avg over 4 imgs)
online = {
    'lan':  {'cheetah_s': 51.353, 'marmot_s': 18.902,
             'cheetah_comm_MiB': 1940.710, 'marmot_comm_MiB': 794.800},
    'wan1': {'cheetah_s': 208.565, 'marmot_s': 81.167,
             'cheetah_comm_MiB': 1940.713, 'marmot_comm_MiB': 794.800},
    'wan2': {'cheetah_s': 230.607, 'marmot_s': 96.760,
             'cheetah_comm_MiB': 1940.710, 'marmot_comm_MiB': 794.800},
    'wan3': {'cheetah_s': 508.368, 'marmot_s': 217.352,
             'cheetah_comm_MiB': 1940.710, 'marmot_comm_MiB': 794.800},
}

# === Offline ===
# Wall-clock = max(client, server) for parallel two-party protocol
# Comm = client_sent + server_sent (both bytes that crossed the wire)
# LAN (canonical) from offline_v4 logs (Apr 30, full SIMD, port 43000)
lan_canon = {
    'fc_t_s': 0.078, 'bn_t_s': 3.640, 'conv_t_s': 31.377,  # max(client,server)
    'fc_c_MiB': 1.988, 'bn_c_MiB': 498.836, 'conv_c_MiB': 1096.834,
}
# Re-measured on this VM, HEXL_DISABLE_AVX512DQ=1 (slow compute path)
# Will be filled in from individual run outputs
offline = {
    # net : { 'wall_s': total, 'fc_t': , 'bn_t': , 'conv_t': , (per-component max),
    #         'fc_c': , 'bn_c': , 'conv_c': , 'simd': 'on' or 'off' }
    'lan_canon':  {'wall_s': 35.095,
                   'fc_t': 0.078, 'bn_t': 3.640, 'conv_t': 31.377,
                   'fc_c': 1.988, 'bn_c': 498.836, 'conv_c': 1096.834,
                   'simd': 'on'},
    'lan_slow':   {'wall_s': 113.391,
                   'fc_t': 0.158, 'bn_t': 5.626, 'conv_t': 96.937,
                   'fc_c': 1.988, 'bn_c': 498.833, 'conv_c': 1096.838,
                   'simd': 'off'},
    'wan1_slow':  {'wall_s': 247.667,
                   'fc_t': 0.318, 'bn_t': 47.081, 'conv_t': 188.253,
                   'fc_c': 1.988, 'bn_c': 498.834, 'conv_c': 1096.835,
                   'simd': 'off'},
    # wan2_slow, wan3_slow: fill from logs
}

def total_comm(d):
    return d['fc_c'] + d['bn_c'] + d['conv_c']

def break_even_time(off_t, c_t, m_t):
    # ceil(off_t / (c_t - m_t)); requires c_t > m_t
    if c_t <= m_t: return float('inf')
    return math.ceil(off_t / (c_t - m_t))

def break_even_comm(off_c, c_c, m_c):
    if c_c <= m_c: return float('inf')
    return math.ceil(off_c / (c_c - m_c))

# Estimate "fast" offline wall under WAN by subtracting slow-compute and adding fast-compute back.
# slow_compute_lan ~ 113.4s (lan_slow wall, since loopback ~ 0 network).
# fast_compute_lan ~ 35.1s (lan_canon wall).
# WAN_fast ~ WAN_slow - (slow_compute_lan - fast_compute_lan) = WAN_slow - 78.3s
SIMD_DELTA = offline['lan_slow']['wall_s'] - offline['lan_canon']['wall_s']
print(f"# SIMD off→on compute saving (constant across networks): {SIMD_DELTA:.1f}s\n")

print("# Offline cost (measured)")
print("net          | wall_s | fc_s   | bn_s   | conv_s  | comm_MiB  | simd")
for k,d in offline.items():
    print(f"{k:12s} | {d['wall_s']:6.2f} | {d['fc_t']:6.3f} | {d['bn_t']:6.3f} | {d['conv_t']:7.3f} | {total_comm(d):9.3f} | {d['simd']}")

print()
print("# Amortization break-even N* (= queries needed for Marmot to net-win vs Cheetah)")
print("net   | offline_t (canon/extrap) | online dt (s) | N*_time | N*_comm")
for net_label, off_key, online_key in [
    ('LAN',  'lan_canon', 'lan'),
    ('WAN1', None,        'wan1'),
    ('WAN2', None,        'wan2'),
    ('WAN3', None,        'wan3'),
]:
    if off_key:
        off_t = offline[off_key]['wall_s']
        off_c = total_comm(offline[off_key])
    else:
        slow_key = f'{online_key}_slow'
        if slow_key not in offline:
            print(f"{net_label}: pending measurement")
            continue
        off_t = offline[slow_key]['wall_s'] - SIMD_DELTA  # extrapolate to full-SIMD
        off_c = total_comm(offline[slow_key])
    on = online[online_key]
    dt = on['cheetah_s'] - on['marmot_s']
    dc = on['cheetah_comm_MiB'] - on['marmot_comm_MiB']
    N_t = break_even_time(off_t, on['cheetah_s'], on['marmot_s'])
    N_c = break_even_comm(off_c, on['cheetah_comm_MiB'], on['marmot_comm_MiB'])
    print(f"{net_label:5s} | {off_t:8.2f} (extrap) | {dt:8.2f}     | {N_t:7d} | {N_c:7d}")
