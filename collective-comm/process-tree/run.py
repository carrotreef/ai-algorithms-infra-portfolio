"""Run from any directory. Output goes into a fresh directory."""
import argparse
import csv
import gzip
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


def summarize(raw, out, repeats):
    groups = defaultdict(list)
    with gzip.open(raw, 'rt') as stream:
        for row in csv.DictReader(stream):
            rep, p, bits, n, batch, buckets, i = map(int, list(row.values())[:7])
            comm, step = float(row['comm_us']), float(row['step_us'])
            assert 0 < comm <= step
            group = groups[rep, p, bits, n, batch, buckets]
            assert i == len(group)
            group.append((comm, step))
    assert len(groups) == repeats * 27
    with (out / 'summary.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('run ranks bits elements local_batch buckets payload_B sent_total_B '
                        'comm_p50_us comm_p95_us step_p50_us step_p95_us '
                        'payload_MB_s samples_s'.split())
        for key, times in groups.items():
            assert len(times) == 100
            _, p, bits, n, batch, _ = key
            size = n * bits // 8
            comm, step = map(sorted, zip(*times))
            writer.writerow([*key, size, 2*(p-1)*size, comm[49], comm[94],
                             step[49], step[94], round(size/comm[49], 2),
                             round(batch*p*1e6/step[49], 2)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true', help='one sweep instead of three')
    args = parser.parse_args()
    out = args.output
    out.mkdir()
    repeats = 1 if args.smoke else 3
    raw = out / 'samples.csv.gz'
    with tempfile.TemporaryDirectory() as temp, gzip.open(raw, 'wt') as f:
        exe = Path(temp) / 'tree'
        subprocess.run(['g++', '-std=c++17', '-pthread', '-O2', '-Wall', '-Wextra',
                        '-Wpedantic', Path(__file__).with_name('bench.cpp'), '-o', exe],
                       check=True)
        f.write('run,ranks,bits,elements,local_batch,buckets,iteration,comm_us,step_us\n')
        for rep in range(1, repeats+1):
            data = subprocess.check_output(['timeout', '120', exe], text=True)
            for line in data.splitlines():
                f.write(f'{rep},{line}\n')
    summarize(raw, out, repeats)
    print(out / 'summary.csv')


if __name__ == '__main__':
    main()
