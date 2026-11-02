#!/usr/bin/env python3
"""Validate a Kalibr raw export against the original DatasetIO recording."""
import argparse
import json
from kalibr_export import validate

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('export_directory')
    args=p.parse_args()
    try:
        print(json.dumps(validate(args.export_directory),indent=2))
    except (ValueError,OSError,KeyError) as exc:
        p.exit(1,str(exc)+'\n')
