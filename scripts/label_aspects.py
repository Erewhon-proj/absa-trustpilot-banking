#!/usr/bin/env python
"""
Label Aspects with Gemini AI

Use Google Gemini 2.0 Flash for aspect extraction and sentiment labeling.
"""

import logging
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.labeling import GeminiLabeler, LabelingConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("logs/labeling_pyabsa.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def main():
    """Label all reviews with aspect extraction."""
    print("\n" + "=" * 60)
    print("  ASPECT LABELING WITH GEMINI AI")
    print("=" * 60)

    # Get API key from environment
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY not found in environment variables!")
        logger.error("Set it in .env file: GEMINI_API_KEY=your_key_here")
        sys.exit(1)

    # Create configuration
    config = LabelingConfig(api_key=api_key, checkpoint_file="labeling_checkpoint.json")

    # Create labeler
    labeler = GeminiLabeler(config)

    # Label reviews
    report = labeler.label_reviews(
        input_file="data/processed/all_reviews_clean.csv",
        output_file="data/final/pyabsa_labeled.csv",
        resume_from_checkpoint=True,
    )

    # Print final report
    print("\n" + "=" * 60)
    print("  LABELING COMPLETED!")
    print("=" * 60)
    print("\nFiles saved:")
    print("   - data/final/pyabsa_labeled.csv")
    print("\nStatistics:")
    print(f"   Total reviews: {report['total_rows']}")
    print(f"   Successful: {report['success_count']}")
    print(f"   Errors: {report['error_count']}")
    print(f"   Skipped: {report['skipped_count']}")
    print("\nCost:")
    print(f"   Total: ${report['total_cost_usd']:.2f} USD")
    print(f"   Per row: ${report['avg_cost_per_row']:.6f} USD")
    print(f"\nTime: {report['elapsed_time_minutes']:.1f} minutes")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
