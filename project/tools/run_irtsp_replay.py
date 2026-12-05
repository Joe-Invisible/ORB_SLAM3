#!/usr/bin/env python3
"""Validate native iRTSP data and run calibrated inertial replay or a visual control."""
import argparse
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from validate_irtsp_dataset import validate
from irtsp_io.provenance import require_source_clock


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def atlas_settings(text, output, load_atlas=None, save_name='atlas.osa'):
    """Override persistence keys in the run copy, using upstream relative stems.

    System prefixes './' and appends '.osa'; absolute paths in its YAML keys
    therefore do not work. Keep save files inside this new run directory.
    """
    text = re.sub(r'^System\.(?:LoadAtlasFromFile|SaveAtlasToFile)\s*:.*\n?', '', text, flags=re.MULTILINE)
    load_path = None
    if load_atlas is not None:
        load_path = load_atlas.expanduser().resolve()
        if load_path.suffix != '.osa' or not load_path.is_file() or load_path.stat().st_size == 0:
            raise ValueError('--load-atlas requires an existing nonempty .osa file')
        stem = os.path.relpath(load_path.with_suffix(''), output)
        text += '\nSystem.LoadAtlasFromFile: '+json.dumps(stem)+'\n'
    save_path = None
    if save_name is not None:
        if Path(save_name).name != save_name or Path(save_name).suffix != '.osa':
            raise ValueError('--save-atlas requires a filename ending in .osa inside the output directory')
        save_path = output/save_name
        if save_path.exists():
            raise ValueError('Refusing to overwrite Atlas: '+str(save_path))
        text += '\nSystem.SaveAtlasToFile: '+json.dumps(Path(save_name).stem)+'\n'
    return text, load_path, save_path


def relay_output(child, log, console):
    """Tee raw bytes, including CR progress, and forward Ctrl+C while draining.

    The child runs in its own session so a terminal Ctrl+C is forwarded once.
    A signal handler (rather than unwinding a read/write on KeyboardInterrupt)
    keeps pending output and final trajectory-export messages in the log.
    """
    def interrupt(signum, frame):
        if child.poll() is None:
            try:
                child.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass

    previous = signal.signal(signal.SIGINT, interrupt)
    try:
        while True:
            data = os.read(child.stdout.fileno(), 65536)
            if not data:
                return child.wait()
            log.write(data)
            log.flush()
            if console is not None:
                console.write(data)
                console.flush()
    finally:
        signal.signal(signal.SIGINT, previous)


def main():
    repo = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('--settings', type=Path, default=repo/'project/config/iRTSP_VIO_20261009.yaml')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fast', action='store_true', help='Unthrottled; use realtime for representative SLAM initialization')
    p.add_argument('--viewer', action='store_true')
    p.add_argument('--load-atlas', type=Path, help='Load a saved .osa Atlas for a new mapping session')
    p.add_argument('--save-atlas', default='atlas.osa', metavar='NAME.osa',
                   help='Save Atlas in the output directory (default: atlas.osa)')
    p.add_argument('--no-save-atlas', action='store_const', const=None, dest='save_atlas',
                   help='Disable reusable Atlas export')
    p.add_argument('--gdb', action='store_true', help='Capture a native crash backtrace under GDB')
    p.add_argument('--sensor', choices=('mono', 'mono-imu'), default='mono-imu')
    p.add_argument('--validation', choices=('quick', 'full'), default='quick',
                   help='quick: timestamps and all PNG headers; full: additionally CRC-check/decompress every image')
    p.add_argument('--quiet', action='store_true', help='Save player output to run.log without echoing it in the terminal')
    p.add_argument('--imu-init-debug', action='store_true', help='Enable detailed per-keyframe IMU INIT DBG tracing')
    p.add_argument('--imu-pred-debug', action='store_true', help='Enable detailed IMU PRED DBG tracing')
    provider = p.add_mutually_exclusive_group()
    provider.add_argument('--mask-cache', type=Path, help='Use precomputed frame-bound masks')
    provider.add_argument('--semantic-model', type=Path, help='Run native CPU segmentation with a local ONNX model')
    p.add_argument('--filter-classes', help='Comma-separated class IDs (native default: 0/person)')
    p.add_argument('--filter-confidence', type=float)
    p.add_argument('--filter-iou', type=float)
    p.add_argument('--filter-dilate', type=int)
    p.add_argument('--filter-threads', type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--observe-masks', action='store_true')
    mode.add_argument('--async-semantics', action='store_true',
                      help='Run native segmentation on keyframes and use persistent point beliefs')
    args = p.parse_args()
    if args.async_semantics and not args.semantic_model:
        p.error('--async-semantics requires --semantic-model')
    if args.observe_masks and not (args.mask_cache or args.semantic_model):
        p.error('--observe-masks requires --mask-cache or --semantic-model')
    if args.mask_cache:
        args.mask_cache = args.mask_cache.expanduser().resolve()
    if args.semantic_model:
        args.semantic_model = args.semantic_model.expanduser().resolve()
        if not args.semantic_model.is_file():
            p.error('--semantic-model must be an existing ONNX file')
    filter_options = {
        name: getattr(args, name.replace('-', '_'))
        for name in ('filter-classes', 'filter-confidence', 'filter-iou', 'filter-dilate', 'filter-threads')
        if getattr(args, name.replace('-', '_')) is not None
    }
    if filter_options and not args.semantic_model:
        p.error('--filter-* options require --semantic-model')
    dataset, output, settings = (v.expanduser().resolve() for v in (args.dataset, args.output, args.settings))
    output.mkdir(parents=True, exist_ok=False)
    info = json.loads((dataset/'session_info.json').read_text())
    if (info.get('irtsp_mode'), info.get('gyro_units'), info.get('accel_units')) != ('raw', 'rad/s', 'm/s^2'):
        raise ValueError('Requires native iRTSP raw SI input')
    require_source_clock(info)
    detail = 'PNG headers' if args.validation == 'quick' else 'every PNG (CRC and decompression)'
    print(f'Checking timestamps, intrinsics and {detail} ({args.validation} validation)...', flush=True)
    validation_start = time.monotonic()
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        passed = validate(dataset, image_validation=args.validation)
    (output/'dataset_validation.json').write_text(buffer.getvalue())
    if not passed:
        raise ValueError('Dataset integrity failed; see dataset_validation.json')
    validation_seconds = time.monotonic() - validation_start
    print(f'Validation passed in {validation_seconds:.2f} s.', flush=True)
    intrinsics = {r['host_ts']: r for r in rows(dataset/'intrinsics.csv')}
    for frame in rows(dataset/'camera.csv'):
        k = intrinsics[frame['intrinsics_host_ts']]
        if (int(frame['width']), int(frame['height'])) != (int(float(k['width'])), int(float(k['height']))):
            raise ValueError('Frame/intrinsics dimension mismatch; restart landscape')
    settings_copy = output/'settings.yaml'
    configured, load_atlas, save_atlas = atlas_settings(settings.read_text(), output, args.load_atlas, args.save_atlas)
    settings_copy.write_text(configured)
    shutil.copyfile(dataset/'session_info.json', output/'source_session_info.json')
    command = [str(repo/'project/apps/orbslam_dataset_player'), str(repo/'Vocabulary/ORBvoc.txt'),
               str(settings_copy), str(dataset), '--sensor', args.sensor,
               '--output-dir', str(output), '--fast' if args.fast else '--realtime']
    if args.mask_cache:
        command += ['--mask-cache', str(args.mask_cache.expanduser().resolve())]
    if args.semantic_model:
        command += ['--semantic-model', str(args.semantic_model)]
    for name, value in filter_options.items():
        command += ['--' + name, str(value)]
    if args.observe_masks:
        command.append('--observe-masks')
    if args.async_semantics:
        command.append('--async-semantics')
    if args.sensor == 'mono-imu':
        command += ['--imu-adapter', 'irtsp']
    if not args.viewer:
        command.append('--no-viewer')
    if args.gdb:
        debugger = shutil.which('gdb')
        if not debugger:
            raise ValueError('--gdb requires gdb to be installed')
        command = [debugger, '--batch', '--return-child-result',
                   '-ex', 'set print thread-events off',
                   '-ex', 'handle SIGINT nostop noprint pass',
                   '-ex', 'run', '-ex', 'thread apply all bt 12', '--args'] + command
    # A pipe would otherwise make C/C++ stdout block-buffered. Keep normal
    # line output timely; explicit flushes and CR frame progress pass through.
    stdbuf = shutil.which('stdbuf')
    if stdbuf:
        command = [stdbuf, '-oL', '-eL'] + command
    child_env = os.environ.copy()
    if args.imu_init_debug:
        child_env['ORB_SLAM3_IMU_INIT_DEBUG'] = '1'
    if args.imu_pred_debug:
        child_env['ORB_SLAM3_IMU_PRED_DEBUG'] = '1'
    imu_init_debug = child_env.get('ORB_SLAM3_IMU_INIT_DEBUG') == '1'
    imu_pred_debug = child_env.get('ORB_SLAM3_IMU_PRED_DEBUG') == '1'
    mask_configuration = json.loads((args.mask_cache/'filter.json').read_text()) if args.mask_cache else None
    mask_mode = 'off'
    if args.async_semantics:
        mask_mode = 'async-keyframes'
    elif args.mask_cache or args.semantic_model:
        mask_mode = 'observe' if args.observe_masks else 'reject'
    manifest = dict(mask_configuration=mask_configuration,
                    mask_cache=str(args.mask_cache) if args.mask_cache else None,
                    semantic_model=str(args.semantic_model) if args.semantic_model else None,
                    semantic_model_sha256=hashlib.sha256(args.semantic_model.read_bytes()).hexdigest() if args.semantic_model else None,
                    filter_options=filter_options,
                    mask_mode=mask_mode,
                    start_utc=datetime.now(timezone.utc).isoformat(), dataset=str(dataset),
                    settings_source=str(settings), settings_sha256=hashlib.sha256(settings.read_bytes()).hexdigest(),
                    command=command, git_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
                    validation_mode=args.validation, validation_seconds=validation_seconds,
                    console_logging=not args.quiet,
                    debugger=args.gdb,
                    imu_init_debug=imu_init_debug,
                    imu_pred_debug=imu_pred_debug,
                    settings_used_sha256=hashlib.sha256(settings_copy.read_bytes()).hexdigest(),
                    load_atlas=str(load_atlas) if load_atlas else None,
                    load_atlas_sha256=hashlib.sha256(load_atlas.read_bytes()).hexdigest() if load_atlas else None,
                    save_atlas=str(save_atlas) if save_atlas else None,
                    calibration_is_independently_validated=False)
    (output/'repository.diff').write_text(subprocess.check_output(['git','diff','--','project','CMakeLists.txt','src/LocalMapping.cc','src/Tracking.cc','src/System.cc','src/Map.cc','src/MapPoint.cc','src/Atlas.cc','src/KeyFrame.cc','src/ORBmatcher.cc','include/KeyFrame.h','include/MapPoint.h','include/ORBmatcher.h','include/Map.h','include/Frame.h','include/System.h','include/Tracking.h'],cwd=repo,text=True))
    # Also retain new adapter sources, which are not part of git diff until committed.
    source_copy = output/'adapter_sources'
    source_copy.mkdir()
    for name in ('IrtspImuAdapter.h', 'IrtspImuAdapter.cc', 'run_irtsp_replay.py', 'prepare_irtsp_settings.py'):
        shutil.copyfile(repo/'project'/('dataset' if name.endswith(('.h', '.cc')) else 'tools')/name, source_copy/name)
    shutil.copyfile(repo/'include/TrajectoryReference.h', source_copy/'TrajectoryReference.h')
    if args.mask_cache or args.semantic_model:
        shutil.copytree(repo/'project/filtering', source_copy/'filtering',
                        ignore=shutil.ignore_patterns('__pycache__'))
    manifest_path = output/'run_info.json'
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print('Running '+args.sensor+' replay. Log: '+str(output/'run.log'), flush=True)
    if load_atlas:
        print('Loading Atlas for multi-session mapping: '+str(load_atlas), flush=True)
    if save_atlas:
        print('Reusable Atlas will be saved to: '+str(save_atlas), flush=True)
    if imu_init_debug:
        print('Detailed IMU initialization tracing enabled.', flush=True)
    if imu_pred_debug:
        print('Detailed IMU prediction tracing enabled.', flush=True)
    with (output/'run.log').open('wb') as log:
        with subprocess.Popen(command, cwd=output, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              bufsize=0, start_new_session=True, env=child_env) as child:
            code = relay_output(child, log, None if args.quiet else sys.stdout.buffer)
    manifest.update(end_utc=datetime.now(timezone.utc).isoformat(), returncode=code)
    if save_atlas:
        saved = save_atlas.is_file() and save_atlas.stat().st_size > 0
        manifest['atlas_saved'] = saved
        if saved:
            manifest['atlas_bytes'] = save_atlas.stat().st_size
            manifest['atlas_sha256'] = hashlib.sha256(save_atlas.read_bytes()).hexdigest()
            print('Atlas file written: '+str(save_atlas), flush=True)
        else:
            print('ERROR: requested Atlas was not saved.', file=sys.stderr, flush=True)
            if code == 0:
                code = 1
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print('Replay exited '+str(code)+'. Results: '+str(output))
    return 0 if code == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
