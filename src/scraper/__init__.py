"""Web scraping module for Trustpilot reviews."""

from src.scraper.database_manager import ReviewDatabase
from src.scraper.trustpilot_scraper import (
    ITALIAN_BANKS,
    ScraperConfig,
    TrustpilotScraper,
    extract_review_data,
    perform_progressive_scroll,
    random_delay,
    simulate_human_behavior,
    verify_page_rating,
)

__all__ = [
    "TrustpilotScraper",
    "ScraperConfig",
    "ReviewDatabase",
    "ITALIAN_BANKS",
    "extract_review_data",
    "perform_progressive_scroll",
    "verify_page_rating",
    "random_delay",
    "simulate_human_behavior",
]
