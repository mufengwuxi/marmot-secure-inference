import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = name => readFileSync(new URL(name, import.meta.url), 'utf8');

// The data files contain only plain identifiers and decimal numbers.
function rows(name, count) {
  const [header, ...lines] = read(name).trim().split(/\r?\n/);
  const keys = header.split(',');
  assert.equal(lines.length, count, name);
  return lines.map(line => {
    const values = line.split(',');
    assert.equal(values.length, keys.length, line);
    return Object.fromEntries(keys.map((key, i) => [key, values[i]]));
  });
}

const t3 = rows('table3.csv', 10);
const t4 = rows('table4.csv', 9);
const t5 = rows('table5.csv', 12);
const runs = rows('offline-runs.csv', 20);
const notes = read('README.md');
const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;
const profiles = ['lan', 'wan1', 'wan2', 'wan3'];

for (const row of t4.filter(r => r.model === 'ResNet-50')) {
  for (const unit of ['s', 'MiB']) {
    const match = t3.find(r => r.metric === unit && r.method === row.method);
    assert.equal(match.total, row['online_' + unit]);
  }
}
for (const row of t5) {
  const traffic = Number(row.online_MiB) + Number(row.offline_MiB);
  assert.equal(traffic.toFixed(2), row.total_MiB, row.method);
  if (row.network === 'LAN') {
    for (const unit of ['s', 'MiB']) {
      const match = t3.find(r => r.metric === unit && r.method === row.method);
      assert.equal(Number(match.total).toFixed(2), row['online_' + unit]);
    }
  }
}
for (const profile of profiles) {
  const sample = runs.filter(r => r.network === profile);
  assert.deepEqual(sample.map(r => r.rep).sort(), ['1','2','3','4','5']);
  for (const row of sample) {
    for (const key of ['client_s', 'server_s', 'offline_MiB']) {
      assert(Number.isFinite(+row[key]) && +row[key] > 0, key);
    }
  }
  const times = sample.map(r => Math.max(+r.client_s, +r.server_s));
  const avg = mean(times);
  const sd = Math.sqrt(times.reduce((s, t) => s + (t - avg) ** 2, 0) / (times.length - 1));
  const traffic = mean(sample.map(r => +r.offline_MiB));
  const label = profile === 'lan' ? 'Local reference' : profile.toUpperCase();
  const line = notes.split(/\r?\n/).find(s => s.startsWith('| ' + label + ' |'));
  const result = avg.toFixed(2) + ' ± ' + sd.toFixed(2);
  assert(line.includes('| ' + result + ' | ' + traffic.toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2}) + ' |'), label);
  console.log(label, result, 's,', traffic.toFixed(2), 'MiB');
}
