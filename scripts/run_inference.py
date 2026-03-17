#!/usr/bin/env python
"""
Run Inference on New Text

Use trained model to predict aspects and sentiments.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.inference import ABSAPredictor, InferenceConfig


def main():
    """Run inference on example text."""
    print("\n" + "=" * 60)
    print("  RUN INFERENCE")
    print("=" * 60)

    # Configuration
    config = InferenceConfig(checkpoint_path="models/best_models/best_model")

    # Create predictor
    predictor = ABSAPredictor(config)

    # Example texts
    texts = [
        "L'app è molto lenta e spesso si blocca.",
        "Il personale della filiale è gentile e disponibile.",
        "Le commissioni sono troppo alte per un conto corrente base.",
    ]

    print("\n📝 Example predictions:")
    print("-" * 60)

    for i, text in enumerate(texts, 1):
        result = predictor.predict(text)
        print(f"\n{i}. Text: {text}")
        print(f"   Aspects: {result['aspects']}")
        print(f"   Sentiments: {result['sentiments']}")

    # Cleanup
    predictor.destroy()

    print("\nInference completed!")


if __name__ == "__main__":
    main()
