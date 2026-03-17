"""
Pytest configuration and shared fixtures.

Provides common fixtures and test utilities for all test modules.
"""

from pathlib import Path
from typing import Generator
from unittest.mock import Mock

import pandas as pd
import pytest

from src.labeling.gemini_client import LabelingConfig
from src.trainer.pyabsa_trainer import TrainingConfig


@pytest.fixture
def temp_db_path(tmp_path: Path) -> Generator[str, None, None]:
    """Create temporary database path."""
    db_path = tmp_path / "test.db"
    yield str(db_path)
    # Cleanup is automatic with tmp_path


@pytest.fixture
def sample_reviews() -> list[dict]:
    """Sample review data for testing."""
    return [
        {
            "bank": "revolut",
            "rating": 5,
            "date": "2024-01-01",
            "title": "Ottimo servizio",
            "text": "L'app funziona benissimo e il personale è gentile.",
        },
        {
            "bank": "fineco",
            "rating": 3,
            "date": "2024-01-02",
            "title": "Discreto",
            "text": "Bonifici gratuiti ma app lenta.",
        },
        {
            "bank": "bbva",
            "rating": 1,
            "date": "2024-01-03",
            "title": "Pessimo",
            "text": "Servizio clienti inesistente.",
        },
    ]


@pytest.fixture
def mock_playwright():
    """Mock Playwright instance."""
    playwright = Mock()
    browser = Mock()
    context = Mock()
    page = Mock()

    playwright.chromium.return_value = browser
    browser.new_context.return_value = context
    context.new_page.return_value = page
    page.viewport_size = {"width": 1920, "height": 1080}

    return {"playwright": playwright, "browser": browser, "context": context, "page": page}


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Create sample DataFrame for testing."""
    return pd.DataFrame(
        [
            {
                "bank": "revolut",
                "rating": 5,
                "date": "2024-01-01",
                "title": "Ottimo",
                "text": "Questa è una recensione molto lunga con molti dettagli.",
            },
            {
                "bank": "fineco",
                "rating": 3,
                "date": "2024-01-02",
                "title": "Bene",
                "text": "Tutto ok.",
            },
            {"bank": "bbva", "rating": 1, "date": "2024-01-03", "title": "Male", "text": "No."},
        ]
    )


@pytest.fixture
def mock_spacy_nlp():
    """Mock spaCy NLP model."""
    nlp = Mock()
    doc = Mock()

    # Mock tokens with POS tags
    token1 = Mock()
    token1.pos_ = "NOUN"
    token1.text = "app"

    token2 = Mock()
    token2.pos_ = "ADJ"
    token2.text = "lunga"

    doc.__iter__ = Mock(return_value=iter([token1, token2]))
    nlp.return_value = doc

    return nlp


@pytest.fixture
def mock_gemini_response() -> dict:
    """Mock Gemini API response."""
    return {"aspect": ["app", "personale"], "sentiment": ["Negative", "Positive"]}


@pytest.fixture
def mock_labeling_config() -> LabelingConfig:
    """Create labeling configuration for testing."""
    return LabelingConfig(api_key="test_key", model_name="gemini-2.0-flash-test", save_every=2)


@pytest.fixture
def mock_training_config() -> TrainingConfig:
    """Create training configuration for testing."""
    return TrainingConfig(dataset_path="tests/fixtures/test_dataset", num_epoch=1, batch_size=2)


@pytest.fixture
def mock_checkpoint_path(tmp_path: Path) -> str:
    """Create mock checkpoint directory."""
    checkpoint_dir = tmp_path / "checkpoints" / "test_model"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return str(checkpoint_dir)
