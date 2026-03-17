#!/usr/bin/env python
"""
Prepare Dataset for PyABSA Training

Convert labeled reviews to PyABSA .dat.atepc format with stratified split.
"""

import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.dataset_preparation import DatasetPreparator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    """Prepare dataset for PyABSA training."""
    print("\n" + "=" * 60)
    print("  PREPARE PYABSA DATASET")
    print("=" * 60)

    preparator = DatasetPreparator()

    preparator.prepare_dataset(
        input_csv="data/final/pyabsa_labeled.csv",
        output_dir="data/final/atepc/banche_italiane",
        random_state=42,
    )

    print("\nDataset preparation completed!")


if __name__ == "__main__":
    main()
