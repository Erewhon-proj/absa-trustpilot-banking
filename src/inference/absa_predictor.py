"""
Model Inference Module

Run inference on new text using trained ABSA models.
"""

from dataclasses import dataclass
from typing import Dict, List

from pyabsa import AspectTermExtraction as ATEPC


@dataclass
class InferenceConfig:
    """Configuration for model inference."""

    checkpoint_path: str
    auto_device: bool = True


class ABSAPredictor:
    """Predict aspects and sentiments from text using trained models."""

    def __init__(self, config: InferenceConfig):
        """
        Initialize the predictor.

        Args:
            config: Inference configuration
        """
        self.config = config
        self.extractor = ATEPC.AspectExtractor(
            checkpoint=config.checkpoint_path, auto_device=config.auto_device
        )

    def predict(self, text: str) -> Dict:
        """
        Predict aspects and sentiments from text.

        Args:
            text: Input text

        Returns:
            Dictionary with aspects and sentiments
        """
        result = self.extractor.extract_aspect(inference_source=[text], pred_sentiment=True)

        # extract_aspect returns a list, get the first result for single text prediction
        if result and len(result) > 0:
            first_result = result[0]
            return {
                "aspects": first_result.get("aspect", []),
                "sentiments": first_result.get("sentiment", []),
            }
        return {"aspects": [], "sentiments": []}

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Predict aspects and sentiments for multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of dictionaries with aspects and sentiments
        """
        results = self.extractor.extract_aspect(inference_source=texts, pred_sentiment=True)

        predictions = []
        for result in results:
            predictions.append(
                {"aspects": result.get("aspect", []), "sentiments": result.get("sentiment", [])}
            )

        return predictions

    def destroy(self):
        """Clean up resources."""
        if hasattr(self, "extractor"):
            self.extractor.destroy()
