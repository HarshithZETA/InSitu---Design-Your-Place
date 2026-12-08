"""
download_ade20k.py

Pre-fetches the ADE20K / MIT Scene Parsing benchmark archive (~1GB) so the
other scripts (inspect_labels.py, train_segformer.py,
evaluate_on_ade20k_val.py) don't have to do it on first run. Optional —
those scripts call the same download automatically if the data isn't
present yet.

Usage:
    python download_ade20k.py
"""

import ade20k_data

if __name__ == "__main__":
    ade20k_data.download_and_extract()
