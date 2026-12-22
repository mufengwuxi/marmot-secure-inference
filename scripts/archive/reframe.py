#!/usr/bin/env python3
"""Reframe offline cost as latency reallocation (not amortization).
Each Marmot offline preprocess is one-time-use (per-query Beaver),
so amortization across queries is *not* claimed."""
import csv, math

# === Inputs ===
# Online (averaged over 4 imgs, full-SIMD hardware, source: paper_network_summary_no_val2.csv)
online = {
    'lan':  {'cheetah_s': 51.353, 'marmot_s': 18.902, 'cheetah_c': 1940.710, 'marmot_c': 794.800},
    'wan1': {'cheetah_s': 208.565,'marmot_s': 81.167, 'cheetah_c': 1940.713, 'marmot_c': 794.800},
    'wan2': {'cheetah_s': 230.607,'marmot_s': 96.760, 'cheetah_c': 1940.710, 'marmot_c': 794.800},
    'wan3': {'cheetah_s': 508.368,'marmot_s': 217.352,'cheetah_c': 1940.710, 'marmot_c': 794.800},
}

# Offline (Marmot only; Cheetah has no analogous phase, only ~4-8s OT setup
# already included in its online wall-clock)
# - LAN: canonical from offline_v4 logs (Apr 30, full SIMD)
# - WAN1/2/3: this VM (HEXL_DISABLE_AVX512DQ=1), SIMD-corrected by subtracting
#   the on-VM compute penalty observed on LAN (113.42 - 35.09 = 78.32s).
offline_raw = {
    'lan':  {'wall_s': 113.417, 'simd':'off',  'note':'mean of 2 runs (113.391, 113.443)'},
    'wan1': {'wall_s': 247.667, 'simd':'off',  'note':'1 run'},
    'wan2': {'wall_s': 258.538, 'simd':'off',  'note':'1 run'},
    'wan3': {'wall_s': 479.485, 'simd':'off',  'note':'1 run'},
}
lan_canon_wall = 35.095  # from offline_v4_*.log (full SIMD)
simd_penalty = offline_raw['lan']['wall_s'] - lan_canon_wall  # 78.32s
offline = {
    'lan':  {'wall_s': lan_canon_wall,
             'source':'offline_v4_*.log Apr 30 (full SIMD canonical)'},
    'wan1': {'wall_s': offline_raw['wan1']['wall_s'] - simd_penalty,
             'source':'this VM HEXL_off, SIMD-corrected'},
    'wan2': {'wall_s': offline_raw['wan2']['wall_s'] - simd_penalty,
             'source':'this VM HEXL_off, SIMD-corrected'},
    'wan3': {'wall_s': offline_raw['wan3']['wall_s'] - simd_penalty,
             'source':'this VM HEXL_off, SIMD-corrected'},
}
offline_comm = 1597.658  # MiB, deterministic (input-independent)

# === Per-query comparison ===
header = ['network','method','user_latency_s','offline_wall_s','total_work_s',
          'online_comm_MiB','offline_comm_MiB','total_comm_MiB','source']
rows = []
for net in ('lan','wan1','wan2','wan3'):
    on = online[net]
    off_t = offline[net]['wall_s']
    src = offline[net]['source']
    rows.append({'network':net,'method':'cheetah',
                 'user_latency_s':on['cheetah_s'],
                 'offline_wall_s':0.0,
                 'total_work_s':on['cheetah_s'],
                 'online_comm_MiB':on['cheetah_c'],
                 'offline_comm_MiB':0.0,
                 'total_comm_MiB':on['cheetah_c'],
                 'source':'no protocol-level offline phase'})
    rows.append({'network':net,'method':'marmot',
                 'user_latency_s':on['marmot_s'],
                 'offline_wall_s':off_t,
                 'total_work_s':off_t + on['marmot_s'],
                 'online_comm_MiB':on['marmot_c'],
                 'offline_comm_MiB':offline_comm,
                 'total_comm_MiB':offline_comm + on['marmot_c'],
                 'source':src})

# Write CSV
with open('/root/marmot_offline_reframed.csv','w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=header)
    w.writeheader(); w.writerows(rows)

# === Print human-readable table ===
print("== Per-query cost (no amortization assumed; offline material is one-time-use) ==\n")
print(f"{'net':>5s} | {'method':>7s} | {'user_lat_s':>10s} | {'off_wall_s':>10s} | {'total_s':>9s} | {'on_comm':>9s} | {'off_comm':>9s} | {'total_comm':>10s}")
print('-'*100)
for r in rows:
    print(f"{r['network']:>5s} | {r['method']:>7s} | "
          f"{r['user_latency_s']:>10.2f} | {r['offline_wall_s']:>10.2f} | "
          f"{r['total_work_s']:>9.2f} | "
          f"{r['online_comm_MiB']:>9.2f} | {r['offline_comm_MiB']:>9.2f} | {r['total_comm_MiB']:>10.2f}")

# === Per-network deltas (Marmot vs Cheetah, per single query) ===
print("\n== Marmot vs Cheetah per query: latency saved vs total work added ==\n")
print(f"{'net':>5s} | {'lat_saved':>11s} | {'lat_saved_%':>12s} | {'work_added':>11s} | {'work_added_%':>13s} | {'comm_added':>12s} | {'comm_added_%':>13s}")
print('-'*120)
for net in ('lan','wan1','wan2','wan3'):
    on = online[net]
    off_t = offline[net]['wall_s']
    lat_saved = on['cheetah_s'] - on['marmot_s']
    lat_pct = 100*lat_saved/on['cheetah_s']
    total_cheetah = on['cheetah_s']
    total_marmot = off_t + on['marmot_s']
    work_added = total_marmot - total_cheetah
    work_pct = 100*work_added/total_cheetah
    comm_cheetah = on['cheetah_c']
    comm_marmot = offline_comm + on['marmot_c']
    comm_added = comm_marmot - comm_cheetah
    comm_pct = 100*comm_added/comm_cheetah
    print(f"{net:>5s} | {lat_saved:>+10.2f}s | {lat_pct:>+11.1f}% | "
          f"{work_added:>+10.2f}s | {work_pct:>+12.1f}% | "
          f"{comm_added:>+10.2f}M | {comm_pct:>+12.1f}%")

print("\n== Reading guide for §V.E or Appendix A ==")
print("""
1) For each query, Marmot reduces *user-perceived* (online) latency by
   57-63% across all four network conditions.
2) The cost paid: *total server-side wall-clock* increases by 5% (LAN) to
   22% (WAN3); total bandwidth increases by 23% across all networks.
3) The contribution is reallocation: offline preprocessing runs *before*
   the query arrives, off the latency-critical path. It cannot be
   amortized across queries because Beaver-style preprocessing material
   is per-query one-time-use (reuse would leak input correlations,
   cf. Appendix A security argument).
4) WAN offline wall-clock is reported as SIMD-corrected: the host VM's
   hypervisor silently disables AVX-512DQ, so HEXL was forced to its
   fallback path. The LAN slowdown observed (35.1s -> 113.4s) was
   subtracted from each WAN measurement to estimate full-SIMD wall-clock.
   See offline_v4_*.log (Apr 30, full SIMD) for the LAN reference run.
""")
