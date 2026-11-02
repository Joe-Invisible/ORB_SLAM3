#!/usr/bin/env python3
"""Export native DatasetIO recordings to Kalibr bagcreater raw folders."""
import argparse
import bisect
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess

IMU_COLUMNS = ['timestamp', 'omega_x', 'omega_y', 'omega_z', 'alpha_x', 'alpha_y', 'alpha_z']


def ns(t):
    if not math.isfinite(t) or t < 0:
        raise ValueError('Source timestamps must be finite and nonnegative')
    return round(t * 1e9)


def check_times(times, label):
    if any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError(label + ': invalid source timestamp')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(label + ': timestamps must be strictly increasing; input is not sorted or repaired')
    integers = [ns(t) for t in times]
    if any(b <= a for a, b in zip(integers, integers[1:])):
        raise ValueError(label + ': timestamp collision after nanosecond rounding')


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def rate(times):
    return (len(times)-1)/(times[-1]-times[0]) if len(times)>1 else None


def stats(values):
    return dict(count=len(values), min=min(values), mean=statistics.mean(values),
                max=max(values), std=statistics.pstdev(values)) if values else dict(count=0, min=None, mean=None, max=None, std=None)


def raw_samples(path):
    rows = read_csv(path)
    samples = [(float(r['host_ts']), tuple(float(r[k]) for k in ('x','y','z'))) for r in rows]
    check_times([t for t, _ in samples], str(path))
    if any(not math.isfinite(v) for _, vec in samples for v in vec):
        raise ValueError(str(path) + ': non-finite measurement')
    return samples


def resample(gyro, accel, max_span_s=None):
    """Retain gyro exactly, interpolate accel only; never extrapolate or sort."""
    check_times([t for t,_ in gyro], 'gyro')
    check_times([t for t,_ in accel], 'accel')
    if any(not math.isfinite(v) for _,vec in gyro+accel for v in vec):
        raise ValueError('Non-finite raw IMU measurement')
    at = [t for t,_ in accel]
    intervals = [b-a for a,b in zip(at,at[1:])]
    threshold = max_span_s if max_span_s is not None else 1.5*statistics.median(intervals) if intervals else .015
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError('Maximum interpolation span must be finite and positive')
    output, spans, following, nearest = [], [], [], []
    omitted = violations = 0
    for t, g in gyro:
        i = bisect.bisect_left(at,t)
        if at:
            candidates = at[max(0,i-1):i+1]
            nearest.append(min(candidates,key=lambda a:abs(a-t))-t)
        if i < len(at) and at[i] == t:
            a, span = accel[i][1], 0.
            following.append(0.)
        elif i == 0 or i == len(at):
            omitted += 1
            continue
        else:
            t0, a0 = accel[i-1]
            t1, a1 = accel[i]
            span = t1-t0
            if span > threshold:
                violations += 1
                continue
            weight = (t-t0)/span
            a = tuple(v0+(v1-v0)*weight for v0,v1 in zip(a0,a1))
            following.append(t1-t)
        output.append((t,g,a))
        spans.append(span)
    report = dict(input_gyro_count=len(gyro), input_accel_count=len(accel), exported_imu_count=len(output),
                  dropped_unbracketed_gyro_count=omitted, interpolation_gap_violations=violations,
                  max_accel_span_s=threshold, accel_interpolation_span_s=stats(spans),
                  following_accel_minus_gyro_s=stats(following), nearest_accel_minus_gyro_s=stats(nearest),
                  gyro_rate_hz=rate([t for t,_ in gyro]), accel_rate_hz=rate(at),
                  output_imu_rate_hz=rate([t for t,_,_ in output]))
    return output, report


def image_size(path):
    from PIL import Image
    with Image.open(path) as image:
        if image.format != 'PNG':
            raise ValueError('Expected lossless PNG: ' + str(path))
        image.load()  # Fully decode, not merely inspect the header.
        return image.size


def camera_source(source):
    rows = read_csv(source/'camera.csv')
    if len(rows)<2:
        raise ValueError('At least two camera frames required')
    times = [float(r['host_ts']) if r.get('host_ts') else int(r['timestamp_ns'])/1e9 for r in rows]
    check_times(times,'camera')
    intrinsic_path = source/'intrinsics.csv'
    intrinsics = {float(r['host_ts']):r for r in read_csv(intrinsic_path)} if intrinsic_path.exists() else None
    sizes = set()
    images = []
    for t, row in zip(times,rows):
        path = (source/row['filename']).resolve()
        if not path.is_relative_to(source):
            raise ValueError('Image path outside source dataset: '+str(path))
        size = image_size(path)
        if row.get('width') and size != (int(row['width']),int(row['height'])):
            raise ValueError('Camera PNG/CSV geometry mismatch')
        if intrinsics is not None:
            if not row.get('intrinsics_host_ts'):
                raise ValueError('Missing frame/intrinsics association')
            match = intrinsics.get(float(row['intrinsics_host_ts']))
            if match is None or abs(float(match['host_ts'])-t)>12e-6:
                raise ValueError('Invalid frame/intrinsics timestamp association')
            if size != (int(float(match['width'])),int(float(match['height']))):
                raise ValueError('Camera/intrinsics geometry mismatch')
        sizes.add(size)
        images.append(path)
    if len(sizes)!=1:
        raise ValueError('Changing camera geometry within session')
    return rows,times,images,next(iter(sizes))


def source_imu(source, mode, metadata):
    if mode == 'omit':
        return [],[]
    present = [(source/(k+'.csv')).exists() for k in ('gyro','accel')]
    if not any(present):
        if mode == 'required' or (source/'imu.csv').exists():
            raise ValueError('Independent gyro.csv and accel.csv required; use --imu omit for camera-only export')
        return [],[]
    if not all(present):
        raise ValueError('Incomplete raw IMU stream pair')
    gyro,accel = (raw_samples(source/(k+'.csv')) for k in ('gyro','accel'))
    if not gyro and not accel and mode == 'auto':
        return [],[]
    if len(gyro)<2 or len(accel)<2:
        raise ValueError('At least two samples of each raw IMU stream required')
    if metadata.get('gyro_units')!='rad/s' or metadata.get('accel_units')!='m/s^2':
        raise ValueError('Session metadata must explicitly declare rad/s and m/s^2')
    return gyro,accel


def load_info(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save_info(output,info):
    temp = output/'export_info.json.tmp'
    temp.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    temp.replace(output/'export_info.json')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()


def validate(output):
    """Read files back; independently calculate each acceleration bracket/value."""
    output = Path(output).expanduser().resolve()
    info = load_info(output/'export_info.json')
    source = Path(info['source_dataset'])
    _,camera_times,images,size = camera_source(source)
    files = list((output/'raw/cam0').iterdir())
    if any(not f.stem.isdecimal() or f.suffix!='.png' for f in files):
        raise ValueError('Invalid integer-nanosecond camera filename')
    files.sort(key=lambda f:int(f.stem))
    expected = [ns(t) for t in camera_times]
    if [int(f.stem) for f in files] != expected:
        raise ValueError('Exported camera timeline differs from source')
    for src,dst in zip(images,files):
        if image_size(dst)!=size or digest(src)!=digest(dst):
            raise ValueError('Image dimensions/content changed: '+str(dst))
    gyro,accel = source_imu(source,info['imu_mode'],load_info(source/'session_info.json'))
    imu_path = output/'raw/imu0.csv'
    combined = read_csv(imu_path) if imu_path.exists() else []
    if bool(gyro) != imu_path.exists():
        raise ValueError('Unexpected or missing imu0.csv')
    if gyro and not combined:
        raise ValueError('Empty combined IMU stream')
    if info.get('gyro_units') != 'rad/s' or info.get('accel_units') != 'm/s^2':
        raise ValueError('Invalid export units')
    if len(files)!=info['camera_frame_count'] or len(combined)!=info['exported_imu_count']:
        raise ValueError('Export metadata counts differ from files')
    if combined:
        if list(combined[0])!=IMU_COLUMNS:
            raise ValueError('Invalid Kalibr IMU columns')
        it = [int(r['timestamp']) for r in combined]
        if any(b<=a for a,b in zip(it,it[1:])):
            raise ValueError('Exported IMU timestamps not strictly increasing')
        at = [t for t,_ in accel]
        expected_rows = []
        for t,g in gyro:
            i=bisect.bisect_left(at,t)
            if i<len(at) and at[i]==t:
                a=accel[i][1]
            elif i==0 or i==len(at):
                continue
            else:
                left,right=accel[i-1],accel[i]
                span=right[0]-left[0]
                if span>info['max_accel_span_s']:
                    raise ValueError('Acceleration interpolation crosses a large gap')
                a=tuple((v0*(right[0]-t)+v1*(t-left[0]))/span for v0,v1 in zip(left[1],right[1]))
            expected_rows.append((ns(t),g,a))
        if len(expected_rows)!=len(combined):
            raise ValueError('Missing/extra combined IMU rows')
        for row,(t,g,a) in zip(combined,expected_rows):
            if int(row['timestamp'])!=t:
                raise ValueError('Output IMU timeline is not original gyro timeline')
            actual = [float(row[k]) for k in IMU_COLUMNS[1:]]
            if actual[:3] != list(g) or any(not math.isclose(v,e,rel_tol=1e-12,abs_tol=1e-12) for v,e in zip(actual[3:],a)):
                raise ValueError('Gyro or interpolated accel differs from source')
        if min(expected[-1],it[-1])<=max(expected[0],it[0]):
            raise ValueError('Camera and IMU time ranges do not overlap')
        if it[0]>expected[0] or it[-1]<expected[-1]:
            raise ValueError('IMU does not cover camera capture interval')
        out_rate=(len(it)-1)/((it[-1]-it[0])*1e-9)
        if not .95*info['gyro_rate_hz']<=out_rate<=1.05*info['gyro_rate_hz']:
            raise ValueError('Output IMU rate differs from gyro source')
    if not 24<=rate(camera_times)<=36:
        raise ValueError('Camera source rate outside expected approximately 30 Hz')
    if gyro and (not 80<=info['gyro_rate_hz']<=120 or not 80<=info['accel_rate_hz']<=120):
        raise ValueError('Raw IMU rate outside expected approximately 100 Hz')
    return dict(passed=True,camera_count=len(files),imu_count=len(combined),dimensions=list(size),
                images_byte_identical=True, interpolation_verified=True if gyro else None,
                units={'gyro':'rad/s','accel':'m/s^2'} if gyro else None)


def export(source,output,imu_mode='auto',image_mode='auto',max_span_s=None,bagcreater=None,make_bag=False,docker_image=None,docker_executable='docker'):
    source,output = (Path(p).expanduser().resolve() for p in (source,output))
    if output.exists():
        raise FileExistsError('Refusing existing output: '+str(output))
    if output.is_relative_to(source):
        raise ValueError('Export must be outside source dataset')
    if make_bag and docker_image and image_mode == 'symlink':
        raise ValueError('Docker bag creation requires auto, hardlink or copy images; source symlinks are outside the container mount')
    metadata = load_info(source/'session_info.json')
    _,times,images,size = camera_source(source)
    gyro,accel = source_imu(source,imu_mode,metadata)
    combined,report = resample(gyro,accel,max_span_s)
    if report['interpolation_gap_violations']:
        raise ValueError('Interpolation gap violations: '+json.dumps(report))
    if gyro and not combined:
        raise ValueError('No bracketed gyro measurements')
    camera_dir = output/'raw/cam0'
    camera_dir.mkdir(parents=True,exist_ok=False)
    info = dict(source_dataset=str(source), source_session_name=metadata.get('session_name') or source.name,
                exported_utc=datetime.now(timezone.utc).isoformat(),camera_frame_count=len(times),
                first_camera_host_ts=times[0], last_camera_host_ts=times[-1],camera_rate_hz=rate(times),
                camera_dimensions=list(size),imu_mode=imu_mode,timestamp_conversion='round(host_ts * 1e9); Python float round-to-nearest, ties-to-even',
                timestamps_rebased=False,kalibr_bagcreater_run=False,bag_path=None,complete=False,
                gyro_units='rad/s',accel_units='m/s^2',image_storage={},**report)
    save_info(output,info)
    try:
        for t,src in zip(times,images):
            dst = camera_dir/(str(ns(t))+'.png')
            used=image_mode
            if image_mode in ('auto','hardlink'):
                try:
                    os.link(src,dst)
                    used='hardlink'
                except OSError:
                    if image_mode=='hardlink': raise
                    shutil.copyfile(src,dst)
                    used='copy'
            elif image_mode=='symlink':
                dst.symlink_to(os.path.relpath(src,dst.parent))
            else:
                shutil.copyfile(src,dst)
            info['image_storage'][used]=info['image_storage'].get(used,0)+1
        if gyro:
            with (output/'raw/imu0.csv').open('w',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(IMU_COLUMNS)
                writer.writerows((ns(t),*g,*a) for t,g,a in combined)
            info['imu_range_ns']=[ns(combined[0][0]),ns(combined[-1][0])]
        save_info(output,info)
        info['validation']=validate(output)
        if make_bag:
            bag=output/(output.name+'.bag')
            if docker_image:
                mount_source=str(output)
                if docker_executable.lower().endswith('.exe'):
                    distro=os.environ.get('WSL_DISTRO_NAME')
                    if not distro:
                        raise RuntimeError('Windows Docker needs WSL_DISTRO_NAME for the dataset bind mount')
                    mount_source='\\\\wsl.localhost\\'+distro+str(output).replace('/','\\')
                info['bagcreater_command']=[docker_executable,'run','--rm','--entrypoint','/bin/bash',
                    '--mount',f'type=bind,source={mount_source},target=/data',docker_image,'-lc',
                    'source /opt/ros/noetic/setup.bash && source /catkin_ws/devel/setup.bash && rosrun kalibr kalibr_bagcreater "$@"',
                    'kalibr-bagcreater','--folder','/data/raw','--output-bag','/data/'+bag.name]
            else:
                executable=bagcreater or shutil.which('kalibr_bagcreater')
                if not executable:
                    raise RuntimeError('kalibr_bagcreater unavailable in PATH; raw export validated. Use --docker-image or a --bagcreater wrapper.')
                info['bagcreater_command']=[executable,'--folder',str(output/'raw'),'--output-bag',str(bag)]
            info['kalibr_bagcreater_run']=True
            save_info(output,info)
            result=subprocess.run(info['bagcreater_command'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            (output/'bagcreater.log').write_text(result.stdout)
            if result.returncode or not bag.is_file():
                raise RuntimeError('Bag creation failed; see bagcreater.log')
            info['bag_path']=str(bag)
        info['complete']=True
    except Exception as exc:
        info['error']=str(exc)
        raise
    finally:
        save_info(output,info)
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--imu',choices=('auto','required','omit'),default='auto')
    p.add_argument('--images',choices=('auto','hardlink','symlink','copy'),default='auto')
    p.add_argument('--max-accel-span-ms',type=float,help='default: 1.5 times measured median accel interval; violations abort export')
    p.add_argument('--make-bag',action='store_true')
    p.add_argument('--docker-image',help='existing ROS Noetic Kalibr image, e.g. kalibr:ros1-20.04; requires --make-bag')
    p.add_argument('--docker-executable',default='docker',help='Docker CLI path, including Windows docker.exe under WSL')
    p.add_argument('--bagcreater',help='executable or wrapper accepting Kalibr folder/output-bag options')
    args=p.parse_args()
    if args.docker_image and (not args.make_bag or args.bagcreater):
        p.error('--docker-image requires --make-bag and cannot be combined with --bagcreater')
    try:
        info=export(args.source,args.output,args.imu,args.images,
                    args.max_accel_span_ms/1000 if args.max_accel_span_ms is not None else None,args.bagcreater,args.make_bag,args.docker_image,args.docker_executable)
    except (ValueError,OSError,RuntimeError) as exc:
        p.exit(1,str(exc)+'\n')
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    main()
