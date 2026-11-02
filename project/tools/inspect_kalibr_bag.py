#!/usr/bin/env python3
"""Run in ROS1 Python: compare every bag message to the Kalibr raw export."""
import argparse
import csv
import json
from pathlib import Path


def inspect(bag_path,raw):
    import rosbag
    raw=Path(raw)
    camera=sorted(int(p.stem) for p in (raw/'cam0').glob('*.png'))
    imu=[]
    if (raw/'imu0.csv').exists():
        with (raw/'imu0.csv').open() as f:
            imu=list(csv.DictReader(f))
    camera_index=imu_index=0
    summaries={}
    with rosbag.Bag(str(bag_path),'r') as bag:
        topics=set(bag.get_type_and_topic_info().topics)
        expected={'/cam0/image_raw'} | ({'/imu0'} if imu else set())
        if topics!=expected:
            raise ValueError('Unexpected bag topics: '+str(topics))
        for topic,msg,t in bag.read_messages():
            stamp=msg.header.stamp.to_nsec()
            if stamp!=t.to_nsec():
                raise ValueError('Header/bag timestamp mismatch')
            summary=summaries.setdefault(topic,dict(count=0,first_ns=stamp,last_ns=stamp))
            if summary['count'] and stamp<=summary['last_ns']:
                raise ValueError('Nonmonotonic bag topic '+topic)
            summary['count']+=1
            summary['last_ns']=stamp
            if topic=='/cam0/image_raw':
                if camera_index>=len(camera) or stamp!=camera[camera_index]:
                    raise ValueError('Bag camera timestamp differs from raw filename')
                if msg.encoding!='mono8' or len(msg.data)!=msg.width*msg.height:
                    raise ValueError('Invalid bag image')
                dimensions=[msg.width,msg.height]
                if 'dimensions' in summary and dimensions!=summary['dimensions']:
                    raise ValueError('Changing bag image geometry')
                summary['dimensions']=dimensions
                camera_index+=1
            else:
                if imu_index>=len(imu):
                    raise ValueError('Extra bag IMU sample')
                row=imu[imu_index]
                if stamp!=int(row['timestamp']):
                    raise ValueError('Bag IMU timestamp differs from raw CSV')
                actual=[msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z,
                        msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z]
                expected_values=[float(row[k]) for k in ('omega_x','omega_y','omega_z','alpha_x','alpha_y','alpha_z')]
                if actual!=expected_values:
                    raise ValueError('Bag IMU measurement differs from raw CSV')
                imu_index+=1
    if camera_index!=len(camera) or imu_index!=len(imu):
        raise ValueError('Bag message counts differ from raw export')
    return dict(passed=True,topics=summaries,original_epoch_preserved=True,
                camera_timestamp_exact=True,imu_timestamp_and_values_exact=True if imu else None)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag',required=True)
    parser.add_argument('--raw',required=True)
    parser.add_argument('--report',help='optional JSON output')
    args=parser.parse_args()
    result=inspect(args.bag,args.raw)
    text=json.dumps(result,indent=2)+'\n'
    if args.report: Path(args.report).write_text(text)
    print(text)
