"""Thin development CLI for the same NativeEngine.fit callable as the API."""
import argparse
import json
from pathlib import Path

from . import NativeEngine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True,
                        help='Model, dataset and training settings as JSON')
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    # fit's explicit signature rejects controller/program/pass-list fields.
    result = NativeEngine().fit(**request)
    print('Native training completed | ' + str(result.metrics_path), flush=True)


if __name__ == '__main__':
    main()
