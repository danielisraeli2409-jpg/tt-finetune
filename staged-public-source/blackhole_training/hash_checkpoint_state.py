"""Short-lived CPU checkpoint hashing, using the unchanged persistence verifier.

The qualification coordinator consumes JSON digests, not a resident Torch
import/model. Invoke only between silicon stages, never as a second device job.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    args = parser.parse_args()
    from blackhole_training.compare_training_resume import _checkpoint_state
    print(json.dumps(_checkpoint_state(args.checkpoint),allow_nan=False))


if __name__ == '__main__':
    main()
