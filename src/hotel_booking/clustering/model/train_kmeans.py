"""Compatibility entry point for python model/train_kmeans.py [k]."""

import argparse

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hotel_booking.clustering.config import N_CLUSTERS
from hotel_booking.clustering.run_kmeans import run_kmeans

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("k", nargs="?", type=int, default=N_CLUSTERS)
    run_kmeans(parser.parse_args().k)
