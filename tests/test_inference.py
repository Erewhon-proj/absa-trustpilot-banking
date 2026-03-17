"""
Test suite for inference module.

Follows Quality Development MOC standards:
- AAA pattern (Arrange, Act, Assert)
- Mocking for PyABSA model dependencies
- Spying for method verification
- Parametrization for various inputs
- Type hinting
- Coverage of inference scenarios
"""

from unittest.mock import Mock, patch

import pytest

from src.inference.absa_predictor import ABSAPredictor, InferenceConfig


class TestInferenceConfig:
    """Test suite for InferenceConfig dataclass."""

    def test_config_defaults(self) -> None:
        """Test InferenceConfig default values."""
        # Arrange & Act
        config = InferenceConfig(checkpoint_path="test_path")

        # Assert
        assert config.checkpoint_path == "test_path"
        assert config.auto_device is True

    @pytest.mark.parametrize("auto_device", [True, False])
    def test_config_auto_device(self, auto_device: bool) -> None:
        """Test auto_device configuration."""
        # Arrange & Act
        config = InferenceConfig(checkpoint_path="test_path", auto_device=auto_device)

        # Assert
        assert config.auto_device == auto_device


class TestABSAPredictor:
    """Test suite for ABSAPredictor class."""

    def test_predictor_initialization(self, mock_checkpoint_path: str) -> None:
        """Test ABSAPredictor initialization."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path, auto_device=True)

        # Act
        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Assert
            assert predictor.config == config
            assert predictor.extractor == mock_extractor_instance
            mock_extractor.assert_called_once_with(
                checkpoint=mock_checkpoint_path, auto_device=True
            )

    @pytest.mark.parametrize(
        "text,expected_aspects,expected_sentiments",
        [
            ("L'app è lenta", ["app"], ["Negative"]),
            ("Servizio eccellente", ["servizio"], ["Positive"]),
            ("Tutto ok", [], []),  # No aspects
        ],
    )
    def test_predict_single_text(
        self,
        text: str,
        expected_aspects: list[str],
        expected_sentiments: list[str],
        mock_checkpoint_path: str,
    ) -> None:
        """Test prediction on single text."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path)

        mock_result = {"aspect": expected_aspects, "sentiment": expected_sentiments}

        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            mock_extractor_instance.extract_aspect.return_value = [mock_result]
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Act
            result = predictor.predict(text)

            # Assert
            assert result["aspects"] == expected_aspects
            assert result["sentiments"] == expected_sentiments
            mock_extractor_instance.extract_aspect.assert_called_once()

    def test_predict_batch(self, mock_checkpoint_path: str) -> None:
        """Test prediction on multiple texts."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path)

        texts = ["L'app è lenta", "Servizio eccellente", "Tutto ok"]

        mock_results = [
            {"aspect": ["app"], "sentiment": ["Negative"]},
            {"aspect": ["servizio"], "sentiment": ["Positive"]},
            {"aspect": [], "sentiment": []},
        ]

        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            mock_extractor_instance.extract_aspect.return_value = mock_results
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Act
            results = predictor.predict_batch(texts)

            # Assert
            assert len(results) == len(texts)
            assert results[0]["aspects"] == ["app"]
            assert results[1]["aspects"] == ["servizio"]
            assert results[2]["aspects"] == []
            mock_extractor_instance.extract_aspect.assert_called_once()

    @pytest.mark.parametrize(
        "texts,count",
        [
            (["text1"], 1),
            (["text1", "text2"], 2),
            (["text1", "text2", "text3", "text4", "text5"], 5),
        ],
    )
    def test_predict_batch_various_sizes(
        self, texts: list[str], count: int, mock_checkpoint_path: str
    ) -> None:
        """Test batch prediction with various batch sizes."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path)

        mock_results = [{"aspect": [], "sentiment": []} for _ in texts]

        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            mock_extractor_instance.extract_aspect.return_value = mock_results
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Act
            results = predictor.predict_batch(texts)

            # Assert
            assert len(results) == count

    def test_predict_empty_text(self, mock_checkpoint_path: str) -> None:
        """Test prediction with empty text."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path)

        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            mock_extractor_instance.extract_aspect.return_value = [{"aspect": [], "sentiment": []}]
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Act
            result = predictor.predict("")

            # Assert
            assert result is not None
            assert "aspects" in result
            assert "sentiments" in result

    def test_predict_long_text(self, mock_checkpoint_path: str) -> None:
        """Test prediction with very long text."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path)

        long_text = "Questa è una recensione molto lunga. " * 50

        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            mock_extractor_instance.extract_aspect.return_value = [
                {"aspect": ["recensione"], "sentiment": ["Neutral"]}
            ]
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Act
            result = predictor.predict(long_text)

            # Assert
            assert result is not None

    def test_destroy(self, mock_checkpoint_path: str) -> None:
        """Test resource cleanup."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path)

        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            mock_extractor_instance.destroy = Mock()
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Act
            predictor.destroy()

            # Assert
            mock_extractor_instance.destroy.assert_called_once()


class TestInferenceEdgeCases:
    """Test suite for edge cases in inference."""

    def test_predict_special_characters(self, mock_checkpoint_path: str) -> None:
        """Test prediction with special characters."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path)

        texts_with_special = [
            "L'app €è lenta!!!",
            "Servizio @ # $ %",
            "😊😊😊",
        ]

        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            mock_extractor_instance.extract_aspect.return_value = [
                {"aspect": [], "sentiment": []} for _ in texts_with_special
            ]
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Act
            results = predictor.predict_batch(texts_with_special)

            # Assert
            assert len(results) == len(texts_with_special)

    def test_predict_unicode_text(self, mock_checkpoint_path: str) -> None:
        """Test prediction with Unicode text."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path)

        unicode_texts = [
            "L'applicazione è ottima",
            "日本語テキスト",
            "Текст на русском",
        ]

        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            mock_extractor_instance.extract_aspect.return_value = [
                {"aspect": [], "sentiment": []} for _ in unicode_texts
            ]
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Act
            results = predictor.predict_batch(unicode_texts)

            # Assert
            assert len(results) == len(unicode_texts)

    def test_predict_mixed_sentiments(self, mock_checkpoint_path: str) -> None:
        """Test prediction with mixed sentiments in same text."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path)

        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            # Mock result with mixed sentiments
            mock_extractor_instance.extract_aspect.return_value = [
                {"aspect": ["app", "servizio"], "sentiment": ["Negative", "Positive"]}
            ]
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Act
            result = predictor.predict("L'app è lenta ma il servizio è buono")

            # Assert
            assert len(result["aspects"]) == 2
            assert len(result["sentiments"]) == 2
            assert result["sentiments"][0] == "Negative"
            assert result["sentiments"][1] == "Positive"


class TestInferenceErrorHandling:
    """Test suite for error handling in inference."""

    def test_predict_with_model_error(self, mock_checkpoint_path: str) -> None:
        """Test prediction handling model errors."""
        # Arrange
        config = InferenceConfig(checkpoint_path=mock_checkpoint_path)

        with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
            mock_extractor_instance = Mock()
            mock_extractor_instance.extract_aspect.side_effect = Exception("Model error")
            mock_extractor.return_value = mock_extractor_instance

            predictor = ABSAPredictor(config)

            # Act & Assert
            with pytest.raises(Exception) as exc_info:
                predictor.predict("test text")

            assert "Model error" in str(exc_info.value)

    def test_predict_with_invalid_checkpoint(self) -> None:
        """Test prediction with invalid checkpoint path."""
        # Arrange
        config = InferenceConfig(checkpoint_path="/invalid/path")

        # Act & Assert
        with pytest.raises(Exception):
            # PyABSA will raise exception for invalid path
            with patch("src.inference.absa_predictor.ATEPC.AspectExtractor") as mock_extractor:
                mock_extractor.side_effect = FileNotFoundError("Checkpoint not found")
                ABSAPredictor(config)
