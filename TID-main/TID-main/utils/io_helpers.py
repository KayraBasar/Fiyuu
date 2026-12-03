# -*- coding: utf-8 -*-
"""
I/O Helper Functions

Directory creation, timestamp generation, and file utilities.
"""

import datetime
import os
from typing import Tuple


def get_timestamp() -> str:
    """Generate a timestamp string for file naming (YY_MM_DD_HHMM)."""
    now = datetime.datetime.now()
    return now.strftime("%y_%m_%d_%H%M")


def create_results_dirs(
    num_features: int,
    timestamp: str,
    base_dir: str = ".",
) -> Tuple[str, str, str, str]:
    """Create the TID results directory structure (`Results_<num_features>/...`)."""
    results_path = os.path.join(base_dir, f"Results_{num_features}")

    if not os.path.exists(results_path):
        os.makedirs(results_path, exist_ok=True)
        print(f"Folder {results_path} created!")
    else:
        print(f"Folder {results_path} already exists")

    figures_dir = os.path.join(results_path, f"Figures{timestamp}")
    confusions_dir = os.path.join(results_path, f"Confusions{timestamp}")

    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(confusions_dir, exist_ok=True)

    results_file = os.path.join(results_path, f"FE_Results_{timestamp}.txt")

    with open(results_file, "w", encoding="utf-8") as f:
        f.write(f" ************ FEATURE ELIMINATIONs and RESULTS {timestamp} *********:\n")

    return results_path, figures_dir, confusions_dir, results_file


def only_upper(s: str) -> str:
    """Extract only uppercase characters from a string."""
    return "".join(c for c in s if c.isupper())
