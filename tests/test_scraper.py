"""
Test suite for scraper module.

Follows Quality Development MOC standards:
- AAA pattern (Arrange, Act, Assert)
- Mocking for external dependencies
- Spying for verification
- Parametrization for multiple test cases
- Type hinting
- Coverage of all code branches
"""

import sqlite3
from typing import Any
from unittest.mock import Mock

import pytest

from src.scraper.database_manager import ReviewDatabase
from src.scraper.trustpilot_scraper import (
    ITALIAN_BANKS,
    ScraperConfig,
    TrustpilotScraper,
    extract_review_data,
    random_delay,
    simulate_human_behavior,
)


class TestReviewDatabase:
    """Test suite for ReviewDatabase class."""

    def test_database_initialization(self, temp_db_path: str) -> None:
        """Test database initialization creates tables."""
        # Arrange
        db = ReviewDatabase(temp_db_path)

        # Act
        conn = sqlite3.connect(temp_db_path)
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='reviews'"
        )
        result = cursor.fetchone()
        conn.close()

        # Assert
        assert result is not None, "Reviews table should be created"
        db.close()

    @pytest.mark.parametrize(
        "text,expected_exists",
        [
            ("This is a test review", False),
            ("Duplicate review", True),
            ("", False),
        ],
    )
    def test_is_duplicate(self, temp_db_path: str, text: str, expected_exists: bool) -> None:
        """Test duplicate detection with various inputs."""
        # Arrange
        db = ReviewDatabase(temp_db_path)

        if expected_exists:
            # Add duplicate first
            db.add_review(
                {"text": text, "bank": "test", "rating": 5, "date": "2024-01-01", "title": "Test"}
            )

        # Act
        result = db.is_duplicate(text)

        # Assert
        assert result == expected_exists

        db.close()

    def test_add_review_success(self, temp_db_path: str, sample_reviews: list[dict]) -> None:
        """Test adding a review successfully."""
        # Arrange
        db = ReviewDatabase(temp_db_path)
        review = sample_reviews[0]

        # Act
        result = db.add_review(review)

        # Assert
        assert result is True, "Review should be added successfully"
        assert db.is_duplicate(review["text"]), "Review should now exist in database"

        db.close()

    def test_add_review_duplicate(self, temp_db_path: str, sample_reviews: list[dict]) -> None:
        """Test adding duplicate review returns False."""
        # Arrange
        db = ReviewDatabase(temp_db_path)
        review = sample_reviews[0]

        # Act
        db.add_review(review)  # First add
        result = db.add_review(review)  # Duplicate add

        # Assert
        assert result is False, "Duplicate review should return False"

        db.close()

    @pytest.mark.parametrize(
        "text,expected_result",
        [
            ("Valid review text", True),
            ("", False),
            (None, False),
        ],
    )
    def test_add_review_invalid_text(
        self, temp_db_path: str, text: str, expected_result: bool
    ) -> None:
        """Test adding review with invalid text."""
        # Arrange
        db = ReviewDatabase(temp_db_path)
        review = {"text": text, "bank": "test", "rating": 5, "date": "2024-01-01", "title": "Test"}

        # Act
        result = db.add_review(review)

        # Assert
        assert result == expected_result

        db.close()

    def test_add_reviews_batch(self, temp_db_path: str, sample_reviews: list[dict]) -> None:
        """Test adding multiple reviews in batch."""
        # Arrange
        db = ReviewDatabase(temp_db_path)

        # Act
        count = db.add_reviews_batch(sample_reviews)

        # Assert
        assert count == len(sample_reviews), "All reviews should be added"
        stats = db.get_stats()
        assert stats["total_reviews"] == len(sample_reviews)

        db.close()

    def test_get_stats(self, temp_db_path: str, sample_reviews: list[dict]) -> None:
        """Test getting database statistics."""
        # Arrange
        db = ReviewDatabase(temp_db_path)
        db.add_reviews_batch(sample_reviews)

        # Act
        stats = db.get_stats()

        # Assert
        assert stats["total_reviews"] == len(sample_reviews)
        assert "by_bank" in stats
        assert "by_rating" in stats
        assert len(stats["by_bank"]) > 0

        db.close()

    def test_context_manager(self, temp_db_path: str) -> None:
        """Test database context manager cleanup."""
        # Arrange & Act
        with ReviewDatabase(temp_db_path) as db:
            db.add_review(
                {"text": "Test", "bank": "test", "rating": 5, "date": "2024-01-01", "title": "Test"}
            )
            conn = db.conn

        # Assert - connection should be closed
        # sqlite3.Connection doesn't have a 'closed' attribute, so we check if we can execute a query
        try:
            conn.execute("SELECT 1")
            assert False, "Database connection should be closed"
        except sqlite3.ProgrammingError:
            # Connection is properly closed
            pass


class TestTrustpilotScraper:
    """Test suite for TrustpilotScraper class."""

    def test_scraper_initialization(self, mock_playwright: dict, temp_db_path: str) -> None:
        """Test scraper initialization."""
        # Arrange
        config = ScraperConfig(db_path=temp_db_path)

        # Act
        scraper = TrustpilotScraper(mock_playwright["playwright"], config)

        # Assert
        assert scraper.config == config
        assert scraper.db is not None
        assert scraper.stats["scraped"] == 0

    @pytest.mark.parametrize(
        "min_sec,max_sec",
        [
            (1.0, 2.0),
            (0.5, 1.5),
            (2.0, 5.0),
        ],
    )
    def test_random_delay_range(self, min_sec: float, max_sec: float, mocker) -> None:
        """Test random delay is within specified range."""
        # Arrange
        mocker.patch("time.sleep")
        mock_uniform = mocker.patch("random.uniform", return_value=1.5)

        # Act
        random_delay(min_sec, max_sec)

        # Assert
        mock_uniform.assert_called_once_with(min_sec, max_sec)

    def test_simulate_human_behavior(self, mock_playwright: dict, mocker) -> None:
        """Test human behavior simulation."""
        # Arrange
        page = mock_playwright["page"]
        page.viewport_size = {"width": 1920, "height": 1080}
        mocker.patch("time.sleep")
        mocker.patch("random.randint", return_value=300)

        # Act
        simulate_human_behavior(page)

        # Assert
        assert page.evaluate.called
        assert page.mouse.move.called

    def test_extract_review_data_success(self, mock_playwright: dict) -> None:
        """Test extracting review data from article element."""
        # Arrange
        article = Mock()
        rating_divs = Mock()
        rating_divs.count.return_value = 1
        rating_divs.first.get_attribute.return_value = "5"

        title_el = Mock()
        title_el.count.return_value = 1
        title_el.inner_text.return_value = "Great app"

        text_el = Mock()
        text_el.count.return_value = 1
        text_el.inner_text.return_value = "Very useful"

        date_el = Mock()
        date_el.count.return_value = 1
        date_el.first.get_attribute.return_value = "2024-01-01"

        article.locator = Mock(side_effect=[rating_divs, title_el, text_el, date_el])

        # Act
        result = extract_review_data(article, "revolut")

        # Assert
        assert result is not None
        assert result["bank"] == "revolut"
        assert result["rating"] == 5
        assert result["title"] == "Great app"

    def test_extract_review_data_no_rating(self, mock_playwright: dict) -> None:
        """Test extracting review with no rating returns None."""
        # Arrange
        article = Mock()
        rating_divs = Mock()
        rating_divs.count.return_value = 0
        article.locator.return_value = rating_divs

        # Act
        result = extract_review_data(article, "revolut")

        # Assert
        assert result is None


class TestScraperConfig:
    """Test suite for ScraperConfig."""

    @pytest.mark.parametrize(
        "field,value",
        [
            ("max_consecutive_duplicates", 5),
            ("max_pages_per_rating", 15),
            ("headless", False),
            ("output_dir", "custom_output"),
        ],
    )
    def test_config_custom_values(self, field: str, value: Any) -> None:
        """Test configuration with custom values."""
        # Arrange & Act
        config = ScraperConfig(**{field: value})

        # Assert
        assert getattr(config, field) == value

    def test_config_defaults(self) -> None:
        """Test configuration default values."""
        # Arrange & Act
        config = ScraperConfig()

        # Assert
        assert config.max_consecutive_duplicates == 3
        assert config.max_pages_per_rating == 10
        assert config.headless is True
        assert config.output_dir == "data/raw"


class TestItalianBanks:
    """Test suite for ITALIAN_BANKS constant."""

    @pytest.mark.parametrize(
        "bank,expected_domain",
        [
            ("revolut", "www.revolut.com"),
            ("fineco", "finecobank.com"),
            ("bbva", "bbva.it"),
        ],
    )
    def test_italian_banks_mapping(self, bank: str, expected_domain: str) -> None:
        """Test Italian banks domain mapping."""
        # Arrange & Act & Assert
        assert ITALIAN_BANKS[bank] == expected_domain

    def test_italian_banks_count(self) -> None:
        """Test that all expected banks are present."""
        # Arrange & Act & Assert
        expected_banks = {
            "revolut",
            "iblbanca",
            "bbva",
            "widiba",
            "fineco",
            "vivibanca",
            "sella",
            "bancamediolanum",
        }
        assert set(ITALIAN_BANKS.keys()) == expected_banks
