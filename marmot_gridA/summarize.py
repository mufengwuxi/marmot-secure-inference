#!/usr/bin/env python3
"""Summarize sweep_results.csv into per-cell aggregates: agreement rate, mean total comm."""
import csv, json, sys, collections, os
PATH = sys.argv[1] if len(sys.argv) > 1 else '/root/marmot_gridA/sweep_results.csv'
agg = collections.defaultdict(lambda: {'n':0,'match':0,'flips':[],'total_MiB':[],'relu_MiB':[],'total_s':[]})
with open(PATH) as f:
    r = csv.DictReader(f)
    for row in r:
        c = row['cell_tag']
        a = agg[c]
        a['n'] += 1
        if row['verdict'] == 'MATCH': a['match'] += 1
        else: a['flips'].append(f"{row['img_tag']}({row['label']}!={row['baseline']})")
        try:
            a['total_MiB'].append(float(row['total_MiB']))
            a['relu_MiB'].append(float(row['relu_MiB']))
            a['total_s'].append(float(row['total_s']))
        except (ValueError, TypeError):
            pass
print(f'{"cell":<24} {"n":>3} {"agree":>5} {"flip":>5} {"total_MiB":>10} {"relu_MiB":>10} {"total_s":>8}  flips')
for c, a in sorted(agg.items()):
    n = a['n']
    avg_tot = sum(a['total_MiB'])/len(a['total_MiB']) if a['total_MiB'] else float('nan')
    avg_rl  = sum(a['relu_MiB'])/len(a['relu_MiB']) if a['relu_MiB'] else float('nan')
    avg_s   = sum(a['total_s'])/len(a['total_s'])   if a['total_s']   else float('nan')
    print(f'{c:<24} {n:>3} {a["match"]:>5} {n-a["match"]:>5} {avg_tot:>10.2f} {avg_rl:>10.2f} {avg_s:>8.2f}  {",".join(a["flips"][:3])}')
