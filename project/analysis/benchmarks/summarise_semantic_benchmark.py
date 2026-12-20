#!/usr/bin/env python3
"""Summarise the results of run_semantic_benchmark.sh.

Reads RESULT_ROOT/manifest.txt (copied there by the runner) for each
sequence's ground truth, alignment and association window. Every completed
run is (re-)evaluated with evaluate_tracked_segments.py, so runs made before
the runner did this are covered too.

For every sequence and configuration, over the repeated runs:

  Failed        runs without a trajectory (the player crashed)
  Multi-map     completed runs that lost tracking and started a new map
  ATE median    ATE RMSE of each run's longest segment, median over runs;
                for a single-map run this is the ATE of the whole run
  ATE min-max   range of the same
  Coverage min  smallest fraction of replayed frames in the longest segment

Writes summary.csv beside the results and prints a Markdown table.
Run with a Python that has numpy (for example the evo environment).

Usage: summarise_semantic_benchmark.py RESULT_ROOT
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_tracked_segments import evaluate  # noqa: E402

CONFIG_ORDER = ['off', 'sync', 'async', 'sync_movers', 'async_movers']


def read_manifest(path):
    sequences = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            continue
        name, data, _settings, _sensor, alignment, t_max_diff = fields
        sequences[name] = {
            'groundtruth': Path(data) / 'groundtruth.txt',
            'alignment': alignment,
            't_max_diff': float(t_max_diff),
        }
    return sequences


def has_trajectory(run_dir):
    return (run_dir / 'CameraTrajectory.txt').is_file()


def config_rank(config):
    return CONFIG_ORDER.index(config) if config in CONFIG_ORDER else len(CONFIG_ORDER)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('result_root', type=Path)
    args = parser.parse_args()

    sequences = read_manifest(args.result_root / 'manifest.txt')

    groups = {}
    for name, sequence in sequences.items():
        for run_dir in sorted((args.result_root / name).glob('*_run*')):
            config = run_dir.name.rsplit('_run', 1)[0]
            result = None
            if has_trajectory(run_dir):
                result = evaluate(run_dir, sequence['groundtruth'], sequence['alignment'],
                                  sequence['t_max_diff'], min_poses=30)
            groups.setdefault((name, config), []).append(result)

    rows = []
    sequence_order = list(sequences)
    keys = sorted(groups, key=lambda key: (sequence_order.index(key[0]), config_rank(key[1])))
    for name, config in keys:
        results = groups[(name, config)]
        completed = [r for r in results if r is not None and 'longest_ate_m' in r]
        ates = [r['longest_ate_m'] for r in completed]
        coverages = [r['longest_fraction'] for r in completed]
        rows.append({
            'sequence': name,
            'config': config,
            'runs': len(results),
            'failed': len(results) - len(completed),
            'multi_map': sum(1 for r in completed if r['maps'] > 1),
            'ate_median_m': statistics.median(ates) if ates else None,
            'ate_min_m': min(ates) if ates else None,
            'ate_max_m': max(ates) if ates else None,
            'coverage_min': min(coverages) if coverages else None,
        })

    with (args.result_root / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def metres(value):
        return 'n/a' if value is None else f'{value:.3f}'

    print('| Sequence | Config | Runs | Failed | Multi-map | ATE median (m) | ATE min–max (m) | Coverage min |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for row in rows:
        coverage = row['coverage_min']
        coverage_text = 'n/a' if coverage is None else f'{100 * coverage:.1f}%'
        print(f"| {row['sequence']} | {row['config']} | {row['runs']} | {row['failed']} | "
              f"{row['multi_map']} | {metres(row['ate_median_m'])} | "
              f"{metres(row['ate_min_m'])}–{metres(row['ate_max_m'])} | {coverage_text} |")


if __name__ == '__main__':
    main()
