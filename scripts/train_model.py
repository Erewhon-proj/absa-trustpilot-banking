#!/usr/bin/env python
"""
Train PyABSA Model

Train Aspect-Based Sentiment Analysis model on labeled dataset.
"""

import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.trainer import PyABSATrainer, TrainingConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    """Train the ABSA model."""
    print("\n" + "=" * 60)
    print("  TRAIN PYABSA MODEL")
    print("=" * 60)

    # Create configuration
    config = TrainingConfig(
        dataset_path="data/final/atepc/banche_italiane",
        num_epoch=10,
        batch_size=8,
        learning_rate=2e-5,
    )

    # Create trainer and train
    trainer = PyABSATrainer(config)
    model_path = trainer.train()

    print("\nTraining completed!")
    print(f"Model saved in: {model_path}")


if __name__ == "__main__":
    main()
