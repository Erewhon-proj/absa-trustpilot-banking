"""
Test suite for labeling module.

Follows Quality Development MOC standards:
- AAA pattern (Arrange, Act, Assert)
- Mocking for external dependencies (Gemini API)
- Spying for API call verification
- Parametrization for various responses
- Type hinting
- Coverage of error scenarios
"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from src.labeling.gemini_client import ASPECT_SCHEMA, CATEGORIES, GeminiLabeler, LabelingConfig


class TestLabelingConfig:
    """Test suite for LabelingConfig dataclass."""

    def test_config_initialization(self) -> None:
        """Test LabelingConfig initialization."""
        # Arrange & Act
        config = LabelingConfig(api_key="test_key")

        # Assert
        assert config.api_key == "test_key"
        assert config.model_name == "gemini-2.0-flash"
        assert config.temperature == 0.1
        assert config.save_every == 100

    @pytest.mark.parametrize(
        "field,value",
        [
            ("model_name", "gemini-2.0-flash-exp"),
            ("temperature", 0.5),
            ("max_output_tokens", 2000),
            ("save_every", 50),
        ],
    )
    def test_config_custom_values(self, field: str, value: Any) -> None:
        """Test configuration with custom values."""
        # Arrange & Act
        config = LabelingConfig(api_key="test_key", **{field: value})

        # Assert
        assert getattr(config, field) == value


class TestGeminiLabeler:
    """Test suite for GeminiLabeler class."""

    def test_labeler_initialization(self, mock_labeling_config: LabelingConfig) -> None:
        """Test GeminiLabeler initialization."""
        # Arrange & Act
        with (
            patch("src.labeling.gemini_client.genai.configure") as mock_configure,
            patch("src.labeling.gemini_client.genai.GenerativeModel") as mock_model_class,
        ):
            labeler = GeminiLabeler(mock_labeling_config)

            # Assert
            assert labeler.config == mock_labeling_config
            assert labeler.api_calls == 0
            assert labeler.success_count == 0
            assert labeler.error_count == 0
            mock_configure.assert_called_once_with(api_key="test_key")
            mock_model_class.assert_called_once_with("gemini-2.0-flash-test")

    def test_estimate_tokens(self) -> None:
        """Test token estimation."""
        # Arrange
        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel"),
        ):
            config = LabelingConfig(api_key="test_key")
            labeler = GeminiLabeler(config)

            # Act
            tokens = labeler.estimate_tokens("test text")

            # Assert
            assert tokens == len("test text") // 4

    @pytest.mark.parametrize(
        "input_tokens,output_tokens,expected_total",
        [
            (1000, 500, 0.000225),  # (1000/1M)*0.075 + (500/1M)*0.30
            (2000, 1000, 0.00045),
            (0, 0, 0),
        ],
    )
    def test_calculate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        expected_total: float,
        mock_labeling_config: LabelingConfig,
    ) -> None:
        """Test cost calculation."""
        # Arrange
        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel"),
        ):
            labeler = GeminiLabeler(mock_labeling_config)

            # Act
            total, input_cost, output_cost = labeler.calculate_cost(input_tokens, output_tokens)

            # Assert
            assert abs(total - expected_total) < 1e-6
            assert input_cost >= 0
            assert output_cost >= 0

    def test_call_gemini_success(self, mock_labeling_config: LabelingConfig, mocker) -> None:
        """Test successful Gemini API call."""
        # Arrange
        mock_response = Mock()
        mock_response.text = (
            '[{"term": "app", "category": "App & Digital Platform", "sentiment": "Positive"}]'
        )
        mock_response.usage_metadata = Mock()
        mock_response.usage_metadata.prompt_token_count = 100
        mock_response.usage_metadata.candidates_token_count = 50

        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel") as mock_model_class,
        ):
            mock_client = Mock()
            mock_model_class.return_value = mock_client
            mock_client.generate_content.return_value = mock_response

            labeler = GeminiLabeler(mock_labeling_config)

            # Act
            result = labeler.call_gemini_with_retry("test text")

            # Assert
            assert result is not None
            assert labeler.api_calls == 1
            mock_client.generate_content.assert_called_once()

    def test_call_gemini_retry_on_failure(
        self, mock_labeling_config: LabelingConfig, mocker
    ) -> None:
        """Test retry logic on API failure."""
        # Arrange
        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel") as mock_model_class,
        ):
            mock_client = Mock()
            mock_model_class.return_value = mock_client

            # Fail twice, then succeed
            mock_client.generate_content.side_effect = [
                Exception("API Error"),
                Exception("API Error"),
                Mock(
                    text="[]",
                    usage_metadata=Mock(prompt_token_count=100, candidates_token_count=50),
                ),
            ]

            labeler = GeminiLabeler(mock_labeling_config)

            # Act
            result = labeler.call_gemini_with_retry("test text")

            # Assert
            assert result is not None
            assert mock_client.generate_content.call_count == 3

    def test_inject_tags_success(self, mock_labeling_config: LabelingConfig) -> None:
        """Test successful tag injection."""
        # Arrange
        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel"),
        ):
            labeler = GeminiLabeler(mock_labeling_config)

            text = "L'app è lenta"
            labels_json = json.dumps([{"term": "app", "category": "App", "sentiment": "Negative"}])

            # Act
            tagged, aspects = labeler.inject_tags(text, labels_json)

            # Assert
            assert "$T$app$T$" in tagged
            assert "app:App:Negative" in aspects
            assert labeler.hallucination_count == 0

    def test_inject_tags_hallucination_detection(
        self, mock_labeling_config: LabelingConfig
    ) -> None:
        """Test hallucination detection when term not in text."""
        # Arrange
        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel"),
        ):
            labeler = GeminiLabeler(mock_labeling_config)

            text = "Il servizio è buono"
            labels_json = json.dumps(
                [{"term": "app", "category": "App", "sentiment": "Negative"}]  # "app" not in text
            )

            # Act
            _, aspects = labeler.inject_tags(text, labels_json)

            # Assert
            assert labeler.hallucination_count == 1
            assert len(aspects) == 0  # Hallucinated term should be removed

    def test_inject_tags_deduplication(self, mock_labeling_config: LabelingConfig) -> None:
        """Test deduplication of duplicate terms."""
        # Arrange
        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel"),
        ):
            labeler = GeminiLabeler(mock_labeling_config)

            text = "L'app è lenta e l'app è buggata"
            labels_json = json.dumps(
                [
                    {"term": "app", "category": "App", "sentiment": "Negative"},
                    {"term": "app", "category": "App", "sentiment": "Negative"},  # Duplicate
                ]
            )

            # Act
            _, aspects = labeler.inject_tags(text, labels_json)

            # Assert
            # Should only have one "app" aspect
            app_aspects = [a for a in aspects if a.startswith("app:")]
            assert len(app_aspects) == 1

    @pytest.mark.parametrize(
        "json_string,expected_valid",
        [
            ("[]", True),
            ("invalid", False),
            ("not a list", False),
        ],
    )
    def test_inject_tags_json_validation(
        self, json_string: str, expected_valid: bool, mock_labeling_config: LabelingConfig
    ) -> None:
        """Test JSON validation in tag injection."""
        # Arrange
        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel"),
        ):
            labeler = GeminiLabeler(mock_labeling_config)
            text = "Test text"

            # Act
            tagged, _ = labeler.inject_tags(text, json_string)

            # Assert
            if expected_valid:
                assert tagged is not None
            else:
                assert tagged is None
                assert labeler.json_error_count > 0

    def test_save_checkpoint(self, mock_labeling_config: LabelingConfig, tmp_path: Path) -> None:
        """Test checkpoint saving."""
        # Arrange
        checkpoint_file = tmp_path / "test_checkpoint.json"

        config = LabelingConfig(api_key="test_key", checkpoint_file=str(checkpoint_file))

        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel"),
        ):
            labeler = GeminiLabeler(config)

            results = ["result1", "result2"]
            metrics = {"success_count": 2, "error_count": 0, "skipped_count": 0}

            # Set instance variables that _save_checkpoint will use
            labeler.success_count = metrics["success_count"]
            labeler.error_count = metrics["error_count"]
            labeler.skipped_count = metrics["skipped_count"]

            # Act
            labeler._save_checkpoint(1, results)

            # Assert
            assert checkpoint_file.exists()
            with open(checkpoint_file, "r", encoding="utf-8") as f:
                checkpoint = json.load(f)

            assert checkpoint["last_index"] == 1
            assert checkpoint["results"] == results

    def test_load_checkpoint(self, mock_labeling_config: LabelingConfig, tmp_path: Path) -> None:
        """Test checkpoint loading."""
        # Arrange
        checkpoint_file = tmp_path / "test_checkpoint.json"
        checkpoint_data = {
            "last_index": 5,
            "results": ["result1"],
            "metrics": {
                "success_count": 1,
                "error_count": 0,
                "skipped_count": 0,
                "categories_distribution": {},
                "sentiment_distribution": {},
                "aspects_per_review": [],
                "total_aspects_extracted": 0,
                "api_calls": 1,
                "total_input_tokens": 100,
                "total_output_tokens": 50,
            },
            "timestamp": "2024-01-01T00:00:00",
        }

        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f)

        config = LabelingConfig(api_key="test_key", checkpoint_file=str(checkpoint_file))

        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel"),
        ):
            labeler = GeminiLabeler(config)

            # Act
            checkpoint = labeler._load_checkpoint()

            # Assert
            assert checkpoint is not None
            assert checkpoint["last_index"] == 5

    def test_restore_metrics(self, mock_labeling_config: LabelingConfig) -> None:
        """Test metrics restoration from checkpoint."""
        # Arrange
        with (
            patch("src.labeling.gemini_client.genai.configure"),
            patch("src.labeling.gemini_client.genai.GenerativeModel"),
        ):
            labeler = GeminiLabeler(mock_labeling_config)

            metrics = {
                "success_count": 10,
                "error_count": 2,
                "skipped_count": 1,
                "categories_distribution": {"App": 5},
                "sentiment_distribution": {"Positive": 5},
                "aspects_per_review": [1, 2],
                "total_aspects_extracted": 3,
                "api_calls": 12,
                "total_input_tokens": 1000,
                "total_output_tokens": 500,
            }

            # Act
            labeler._restore_metrics(metrics)

            # Assert
            assert labeler.success_count == 10
            assert labeler.error_count == 2
            assert labeler.categories_distribution["App"] == 5


class TestAspectSchema:
    """Test suite for aspect schema validation."""

    def test_aspect_schema_structure(self) -> None:
        """Test that aspect schema has correct structure."""
        # Arrange & Act & Assert
        assert ASPECT_SCHEMA["type"] == "ARRAY"
        assert "items" in ASPECT_SCHEMA
        assert ASPECT_SCHEMA["items"]["type"] == "OBJECT"


class TestCategories:
    """Test suite for aspect categories."""

    @pytest.mark.parametrize(
        "expected_category",
        [
            "Customer Support & Staff",
            "App & Digital Platform",
            "Fees & Costs",
        ],
    )
    def test_categories_include_expected(self, expected_category: str) -> None:
        """Test that expected categories are present."""
        # Arrange & Act & Assert
        assert expected_category in CATEGORIES

    def test_categories_count(self) -> None:
        """Test that we have the expected number of categories."""
        # Arrange & Act & Assert
        assert len(CATEGORIES) == 7
