"""
Trustpilot Web Scraper Module

Reusable module containing classes and functions common to both
the main scraper and tests.
"""

import os
import random
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd
from playwright.sync_api import Browser, BrowserContext, Page

from src.scraper.database_manager import ReviewDatabase

# =============================================================================
# CONFIGURATION
# =============================================================================


@dataclass
class ScraperConfig:
    """Configuration for Trustpilot scraper."""

    max_consecutive_duplicates: int = 3
    max_reviews_per_rating: Optional[int] = None
    max_pages_per_rating: int = 10
    min_delay_page: float = 4.0
    max_delay_page: float = 9.0
    min_delay_bank: float = 15.0
    max_delay_bank: float = 25.0
    min_delay_mouse: float = 0.5
    max_delay_mouse: float = 2.0
    headless: bool = True
    output_dir: str = "data/raw"
    timeout_ms: int = 60000
    db_path: str = "scraping_state.db"


ITALIAN_BANKS = {
    "revolut": "www.revolut.com",
    "iblbanca": "iblbanca.it",
    "bbva": "bbva.it",
    "widiba": "www.widiba.it",
    "fineco": "finecobank.com",
    "vivibanca": "vivibanca.it",
    "sella": "www.sella.it",
    "bancamediolanum": "www.bancamediolanum.it",
}

# Common viewport sizes to simulate different devices
VIEWPORTS = [
    {"width": 1920, "height": 1080},  # Desktop Full HD
    {"width": 1366, "height": 768},  # Laptop
    {"width": 1440, "height": 900},  # Laptop large
    {"width": 1536, "height": 864},  # Laptop mid
    {"width": 2560, "height": 1440},  # Desktop 2K
]

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (AppleChromium) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
]


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================


def random_delay(min_sec: float, max_sec: float) -> None:
    """Generate a random pause between min_sec and max_sec seconds."""
    delay = random.uniform(min_sec, max_sec)
    time.sleep(delay)


def simulate_human_behavior(page: Page) -> None:
    """Simulate human behavior with scrolling and mouse movements."""
    scroll_amount = random.randint(200, 600)
    page.evaluate(f"window.scrollBy(0, {scroll_amount})")
    time.sleep(random.uniform(0.3, 0.8))

    if random.random() < 0.3:
        page.evaluate(f"window.scrollBy(0, -{scroll_amount // 2})")
        time.sleep(random.uniform(0.2, 0.5))

    try:
        viewport = page.viewport_size
        if viewport:
            x = random.randint(100, viewport["width"] - 100)
            y = random.randint(100, viewport["height"] - 100)
            page.mouse.move(x, y)
    except Exception:
        pass


def extract_review_data(article, bank_name: str) -> Optional[Dict]:
    """
    Extract review data from article element.

    Args:
        article: Playwright article element
        bank_name: Name of the bank

    Returns:
        Dictionary with review data or None if error
    """
    try:
        # Extract rating
        rating_divs = article.locator("[data-service-review-rating]")
        if rating_divs.count() == 0:
            return None

        rating_attr = rating_divs.first.get_attribute("data-service-review-rating")
        if not rating_attr:
            return None
        rating = int(rating_attr)

        # Extract title
        title_el = article.locator("h2[data-service-review-title-typography='true']")
        title = title_el.inner_text().strip() if title_el.count() > 0 else ""

        # Extract text (optional)
        text_el = article.locator("p[data-service-review-text-typography='true']")
        text = text_el.inner_text().strip() if text_el.count() > 0 else ""

        # Extract date
        date_el = article.locator("time[data-service-review-date-time-ago='true']")
        date = date_el.first.get_attribute("datetime") if date_el.count() > 0 else ""

        # Accept reviews with title or text
        if rating and (title or text):
            review_text = text if text else title
            return {
                "bank": bank_name,
                "rating": rating,
                "date": date,
                "title": title,
                "text": review_text,
            }
        return None

    except Exception:
        return None


def perform_progressive_scroll(page: Page) -> None:
    """Execute progressive scrolling to activate lazy loading."""
    for i in range(5):
        scroll_amount = (i + 1) * 300
        page.evaluate(f"window.scrollBy(0, {scroll_amount})")
        time.sleep(0.8)

    # Scroll back up a bit
    page.evaluate("window.scrollBy(0, -500)")
    time.sleep(1)


def verify_page_rating(articles, expected_rating: int) -> bool:
    """
    Verify that reviews on the page have the expected rating.

    Args:
        articles: List of article elements
        expected_rating: Expected rating (1-5)

    Returns:
        True if rating is correct, False otherwise
    """
    sample_ratings = []
    check_count = min(5, len(articles))

    for i in range(check_count):
        try:
            rating_divs = articles[i].locator("[data-service-review-rating]")
            if rating_divs.count() > 0:
                rating_attr = rating_divs.first.get_attribute("data-service-review-rating")
                if rating_attr:
                    sample_ratings.append(int(rating_attr))
        except Exception:
            pass

    if sample_ratings:
        most_common = max(set(sample_ratings), key=sample_ratings.count)

        if most_common != expected_rating:
            return False

    return True


# =============================================================================
# MAIN CLASS
# =============================================================================


class TrustpilotScraper:
    """Trustpilot scraper with duplicate tracking and optimizations."""

    def __init__(self, playwright_instance, config: ScraperConfig = None):
        """
        Initialize the scraper.

        Args:
            playwright_instance: Playwright instance
            config: Optional configuration
        """
        self.config = config or ScraperConfig()
        self.playwright = playwright_instance
        self.browser: Optional[Browser] = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        self.db = ReviewDatabase(self.config.db_path)
        self.db_stats = None

        self.stats = {"scraped": 0, "duplicates": 0, "errors": 0}

    def _setup_browser(self) -> None:
        """Configure and launch browser with anti-detection measures."""
        self.browser = self.playwright.chromium.launch(
            headless=self.config.headless,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
            ],
        )

        # Random viewport to simulate different devices
        viewport = random.choice(VIEWPORTS)

        self.context = self.browser.new_context(
            user_agent=random.choice(USER_AGENTS),
            viewport=viewport,
            locale="it-IT",
            timezone_id="Europe/Rome",
        )

        self.context.set_extra_http_headers(
            {
                "Accept-Language": "it-IT,it;q=0.9,en-US;q=0.8,en;q=0.7",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Referer": "https://www.google.com/",
            }
        )

        self.page = self.context.new_page()

        self.page.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {
                get: () => undefined
            });
        """)

    def _load_page(self, url: str, expected_rating: int) -> bool:
        """
        Load a page and verify the rating.

        Args:
            url: URL to load
            expected_rating: Expected rating

        Returns:
            True if page loaded correctly, False otherwise
        """
        try:
            # Complete reset
            self.page.goto("about:blank", wait_until="commit")
            time.sleep(1.5)

            # Load URL
            self.page.goto(url, wait_until="domcontentloaded", timeout=self.config.timeout_ms)
            self.page.wait_for_selector("article", timeout=20000)
            time.sleep(3)

            # Scrolling for lazy loading
            perform_progressive_scroll(self.page)

            # Random human behavior simulation
            simulate_human_behavior(self.page)

            # Wait for articles
            self.page.wait_for_selector("article", timeout=20000)
            time.sleep(2)

            return True

        except Exception:
            return False

    def _extract_reviews_from_page(self, bank_name: str, stop_on_duplicates: int = 3) -> List[Dict]:
        """
        Extract reviews from current page.

        Args:
            bank_name: Name of the bank
            stop_on_duplicates: Number of consecutive duplicates to stop

        Returns:
            List of new reviews found
        """
        # XPath for articles after "All reviews" (excludes ads)
        articles_xpath = (
            "//h2[contains(@class, 'CDS_Typography_appearance-default') "
            "and contains(text(), 'Tutte le recensioni')]/following::article"
        )
        articles = self.page.locator(articles_xpath).all()

        if not articles:
            return []

        new_reviews = []
        consecutive_duplicates = 0
        processed_count = 0

        for article in articles:
            review_data = extract_review_data(article, bank_name)
            if not review_data:
                continue

            processed_count += 1

            # Duplicate check and save
            if self.db.add_review(review_data):
                new_reviews.append(review_data)
                self.stats["scraped"] += 1
                consecutive_duplicates = 0
            else:
                self.stats["duplicates"] += 1
                consecutive_duplicates += 1

                # Stop if too many consecutive duplicates
                if consecutive_duplicates >= stop_on_duplicates:
                    break

        return new_reviews

    def _scrape_page(self, url: str, bank_name: str, expected_rating: int = None) -> List[Dict]:
        """
        Scrape a single page.

        Args:
            url: Page URL
            bank_name: Name of the bank
            expected_rating: Expected rating (optional)

        Returns:
            List of new reviews found
        """
        # Extract rating from URL if not provided
        if expected_rating is None:
            match = re.search(r"stars=(\d)", url)
            if match:
                expected_rating = int(match.group(1))

        # Load page
        if not self._load_page(url, expected_rating):
            self.stats["errors"] += 1
            return []

        # Verify rating
        articles_xpath = (
            "//h2[contains(@class, 'CDS_Typography_appearance-default') "
            "and contains(text(), 'Tutte le recensioni')]/following::article"
        )
        articles = self.page.locator(articles_xpath).all()

        if not verify_page_rating(articles, expected_rating):
            self.page.reload(wait_until="domcontentloaded")
            time.sleep(5)
            articles = self.page.locator(articles_xpath).all()

        # Extract reviews
        new_reviews = self._extract_reviews_from_page(
            bank_name, self.config.max_consecutive_duplicates
        )

        random_delay(self.config.min_delay_page, self.config.max_delay_page)
        return new_reviews

    def scrape_bank(self, bank_name: str, domain: str) -> int:
        """
        Complete scraping of a bank for all ratings.

        Args:
            bank_name: Name of the bank
            domain: Trustpilot domain

        Returns:
            Number of new reviews found
        """
        all_reviews = []
        self._setup_browser()

        for rating in range(1, 6):
            # Pause between ratings (don't close browser/database)
            if rating > 1:
                time.sleep(2)

            page_idx = 1
            consecutive_duplicate_pages = 0
            rating_review_count = 0

            while page_idx <= self.config.max_pages_per_rating:
                # Build URL (page 1 has no page parameter)
                if page_idx == 1:
                    url = f"https://it.trustpilot.com/review/{domain}?stars={rating}"
                else:
                    url = (
                        f"https://it.trustpilot.com/review/{domain}?page={page_idx}&stars={rating}"
                    )

                try:
                    page_reviews = self._scrape_page(url, bank_name, expected_rating=rating)

                    if page_reviews:
                        consecutive_duplicate_pages = 0
                        rating_review_count += len(page_reviews)
                        all_reviews.extend(page_reviews)

                        if (
                            self.config.max_reviews_per_rating
                            and rating_review_count >= self.config.max_reviews_per_rating
                        ):
                            break
                    else:
                        consecutive_duplicate_pages += 1

                        if consecutive_duplicate_pages >= self.config.max_consecutive_duplicates:
                            break

                    page_idx += 1

                except Exception:
                    break

        # Save reviews (without closing anything!)
        saved_count = self._save_reviews(bank_name, all_reviews)

        # Save partial statistics
        self.db_stats = self.db.get_stats()

        return saved_count

    def _save_reviews(self, bank_name: str, reviews: List[Dict]) -> int:
        """
        Save reviews to CSV.

        Args:
            bank_name: Name of the bank
            reviews: List of reviews

        Returns:
            Number of reviews saved
        """
        if not reviews:
            return 0

        os.makedirs(self.config.output_dir, exist_ok=True)
        filename = f"{self.config.output_dir}/reviews_{bank_name}.csv"

        df = pd.DataFrame(reviews)
        df.to_csv(filename, index=False, encoding="utf-8")

        return len(reviews)

    def _cleanup(self) -> None:
        """Clean up resources: close database and browser."""
        if self.db:
            self.db.close()

        if self.context:
            self.context.close()
        if self.browser:
            self.browser.close()

    def cleanup_all(self) -> None:
        """Close everything (database + browser). Call at end of complete scraping."""
        self._cleanup()

    def print_final_stats(self):
        """Print final statistics of the session."""
        db_stats = self.db_stats
        if db_stats is None and self.db:
            try:
                db_stats = self.db.get_stats()
            except Exception:
                pass

        print("\n" + "=" * 60)
        print("  FINAL STATISTICS")
        print("=" * 60)
        print("\nCurrent session:")
        print(f"   New reviews: {self.stats['scraped']}")
        print(f"   Duplicates avoided: {self.stats['duplicates']}")
        print(f"   Errors: {self.stats['errors']}")

        if db_stats:
            print("\nTotal database:")
            print(f"   Total reviews: {db_stats['total_reviews']}")
            print("   By bank:")
            for bank, count in db_stats["by_bank"].items():
                print(f"      {bank}: {count}")

            print("\n   By rating:")
            for rating, count in sorted(db_stats["by_rating"].items()):
                print(f"      Rating {rating}: {count}")

        print("\n" + "=" * 60)
