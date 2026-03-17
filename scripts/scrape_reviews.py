#!/usr/bin/env python
"""
Scrape Trustpilot Reviews for Italian Banks

Main entry point for web scraping pipeline.
"""

import logging
import random
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.scraper import ITALIAN_BANKS, ScraperConfig, TrustpilotScraper

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    """Execute complete scraping for all configured banks."""
    config = ScraperConfig()

    print("\n" + "=" * 60)
    print("  TRUSTPILOT SCRAPING - ITALIAN BANKS")
    print("=" * 60)
    print("\nConfiguration:")
    print(f"   - Banks: {list(ITALIAN_BANKS.keys())}")
    print(f"   - Max pages per rating: {config.max_pages_per_rating}")
    print(f"   - Max consecutive duplicates: {config.max_consecutive_duplicates}")
    print(f"   - Headless: {config.headless}")
    print(f"   - Output: {config.output_dir}/")
    print(f"   - Database: {config.db_path}")
    print("\n" + "=" * 60 + "\n")

    with sync_playwright() as p:
        scraper = TrustpilotScraper(p, config)

        for bank_name, domain in ITALIAN_BANKS.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"  BANK: {bank_name.upper()} ({domain})")
            logger.info(f"{'='*60}\n")

            scraper.scrape_bank(bank_name, domain)

            # Random delay between banks
            delay = random.uniform(config.min_delay_bank, config.max_delay_bank)
            logger.info("Pause between banks...")
            time.sleep(delay)

        # Final statistics (before closing)
        scraper.print_final_stats()

        # Close everything (database + browser)
        scraper.cleanup_all()

    logger.info("\n[COMPLETED] Process completed successfully!")

    # Reopen database only for final CSV export
    from src.scraper.database_manager import ReviewDatabase

    with ReviewDatabase(config.db_path) as db:
        db.export_to_csv(f"{config.output_dir}/all_reviews.csv")
        logger.info(f"Exported complete CSV: {config.output_dir}/all_reviews.csv")


if __name__ == "__main__":
    main()
