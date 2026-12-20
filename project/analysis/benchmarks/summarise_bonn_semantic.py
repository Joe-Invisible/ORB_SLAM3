#!/usr/bin/env python3
"""Summarise the results of run_bonn_semantic.sh.

For every sequence and configuration this reports, over the repeated runs:

- failed runs: runs without an ATE result (the player crashed or wrote
  no trajectory); they are excluded from the other columns;
- ATE RMSE (m) from each run's ape.txt: median, minimum and maximum;
- tracked poses as a fraction of the replayed frames (from tracking.csv);
- the number of maps ORB-SLAM3 created (more than one means tracking was
  lost and a new map started; only the active map's poses are evaluated).

Writes summary.csv beside the results and prints a Markdown table.

Usage: summarise_bonn_semantic.py RESULT_ROOT
"""

import argparse
import csv
import re
import statistics
from pathlib import Path

CONFIG_ORDER = ['off', 'sync', 'async']


def read_ate_rmse(run_dir):
    """Return the ATE RMSE from evo's ape.txt, or None if absent."""
    ape = run_dir / 'ape.txt'
    if not ape.is_file():
        return None
    for line in ape.read_text().splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] == 'rmse':
            return float(fields[1])
    return None


def count_lines(path, skip_comments=True):
    if not path.is_file():
        return 0
    count = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        if skip_comments and line.startswith('#'):
            continue
        count += 1
    return count


def count_maps(run_dir):
    console = run_dir / 'console.log'
    if not console.is_file():
        return 0
    return len(re.findall(r'^Creation of new map with id', console.read_text(), re.MULTILINE))


def summarise_run(run_dir):
    frames = count_lines(run_dir / 'tracking.csv') - 1   # minus header
    poses = count_lines(run_dir / 'CameraTrajectory.txt')
    return {
        'ate': read_ate_rmse(run_dir),
        'tracked_fraction': poses / frames if frames > 0 else None,
        'maps': count_maps(run_dir),
    }


def collect(result_root):
    """Group run summaries by (sequence, configuration)."""
    groups = {}
    for run_dir in sorted(result_root.glob('*/*_run*')):
        if not run_dir.is_dir():
            continue
        sequence = run_dir.parent.name
        config = run_dir.name.rsplit('_run', 1)[0]
        groups.setdefault((sequence, config), []).append(summarise_run(run_dir))
    return groups


def config_rank(config):
    if config in CONFIG_ORDER:
        return CONFIG_ORDER.index(config)
    return len(CONFIG_ORDER)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('result_root', type=Path)
    args = parser.parse_args()

    groups = collect(args.result_root)
    keys = sorted(groups, key=lambda key: (key[0], config_rank(key[1])))

    rows = []
    for sequence, config in keys:
        runs = groups[(sequence, config)]
        completed = [run for run in runs if run['ate'] is not None]
        ates = [run['ate'] for run in completed]
        fractions = [run['tracked_fraction'] for run in completed
                     if run['tracked_fraction'] is not None]
        rows.append({
            'sequence': sequence,
            'config': config,
            'runs': len(runs),
            'failed': len(runs) - len(completed),
            'ate_median_m': statistics.median(ates) if ates else None,
            'ate_min_m': min(ates) if ates else None,
            'ate_max_m': max(ates) if ates else None,
            'tracked_fraction_min': min(fractions) if fractions else None,
            'max_maps': max((run['maps'] for run in completed), default=0),
        })

    with (args.result_root / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def metres(value):
        return 'n/a' if value is None else f'{value:.4f}'

    print('| Sequence | Config | Runs | Failed | ATE median (m) | ATE min–max (m) | Tracked (min) | Max maps |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for row in rows:
        tracked = row['tracked_fraction_min']
        tracked_text = 'n/a' if tracked is None else f'{100 * tracked:.1f}%'
        print(f"| {row['sequence']} | {row['config']} | {row['runs']} | {row['failed']} | "
              f"{metres(row['ate_median_m'])} | "
              f"{metres(row['ate_min_m'])}–{metres(row['ate_max_m'])} | "
              f"{tracked_text} | {row['max_maps']} |")


if __name__ == '__main__':
    main()
