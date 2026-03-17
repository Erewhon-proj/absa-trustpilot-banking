#!/usr/bin/env python
"""
Clean and Filter Reviews

Filter short reviews using POS tagging with spaCy.
"""

import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.processor import ReviewFilter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    """Filter and clean reviews dataset."""
    print("\n" + "=" * 60)
    print("  CLEAN AND FILTER REVIEWS")
    print("=" * 60)

    filter_obj = ReviewFilter()

    filter_obj.filter_short_reviews_with_pos(
        input_file="data/raw/all_reviews.csv", output_dir="data/processed", min_words=5
    )

    print("\nData cleaning completed!")


if __name__ == "__main__":
    main()
