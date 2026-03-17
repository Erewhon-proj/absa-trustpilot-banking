"""
PyABSA Training Module

Train Aspect-Based Sentiment Analysis models using PyABSA
on Italian bank reviews dataset.
"""

import logging
import os
import warnings
from dataclasses import dataclass
from typing import Any

from pyabsa import AspectTermExtraction as ATEPC

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for PyABSA training."""

    # Dataset
    dataset_path: str = "data/final/atepc/banche_italiane"

    # Model
    pretrained_bert: str = "dbmdz/bert-base-italian-xxl-cased"
    model_type = ATEPC.ATEPCModelList.LCF_ATEPC

    # Training parameters
    num_epoch: int = 10
    batch_size: int = 8
    learning_rate: float = 2e-5
    max_seq_len: int = 256
    patience: int = 3
    warmup_steps: int = 50
    dropout: float = 0.3

    # Optimization
    gradient_accumulation_steps: int = 2
    use_amp: bool = True

    # LCF specific
    lcf: str = "cdw"
    srd: int = 3
    window: str = "lr"

    # System
    seed: int = 42
    auto_device: bool = True

    # Paths
    checkpoint_dir: str = "models/recovery_checkpoints"
    inference_dir: str = "models/best_models"


class PyABSATrainer:
    """Train PyABSA models for aspect extraction and sentiment classification."""

    def __init__(self, config: TrainingConfig):
        """
        Initialize the trainer.

        Args:
            config: Training configuration
        """
        self.config = config
        self._setup_directories()

    def _setup_directories(self):
        """Create necessary directories."""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.inference_dir, exist_ok=True)

    def _create_config(self) -> Any:
        """Create PyABSA configuration from training config."""
        # Load base English configuration
        config = ATEPC.ATEPCConfigManager.get_atepc_config_english()

        # Update with custom settings
        config.pretrained_bert = self.config.pretrained_bert
        config.dataset = self.config.dataset_path
        config.model = self.config.model_type

        # Training parameters
        config.num_epoch = self.config.num_epoch
        config.train_batch_size = self.config.batch_size
        config.eval_batch_size = self.config.batch_size
        config.batch_size = self.config.batch_size
        config.learning_rate = self.config.learning_rate
        config.max_seq_len = self.config.max_seq_len

        # Regularization
        config.patience = self.config.patience
        config.warmup_steps = self.config.warmup_steps
        config.dropout = self.config.dropout

        # Optimization
        config.gradient_accumulation_steps = self.config.gradient_accumulation_steps
        config.use_amp = self.config.use_amp

        # LCF specific
        config.lcf = self.config.lcf
        config.SRD = self.config.srd
        config.window = self.config.window

        # System
        config.seed = self.config.seed
        config.cache_dataset = True
        config.evaluate_begin = 1
        config.log_step = 5
        config.save_mode = "best"

        return config

    def train(self, from_checkpoint: str = "") -> str:
        """
        Train the model.

        Args:
            from_checkpoint: Path to checkpoint to resume from

        Returns:
            Path to best model
        """
        print("=" * 60)
        print("  PyABSA Training - Italian Bank Reviews")
        print("=" * 60)

        # Create configuration
        config = self._create_config()

        # Verify dataset files exist
        self._verify_dataset()

        # Print configuration summary
        self._print_config_summary(config)

        try:
            # Create trainer
            trainer = ATEPC.ATEPCTrainer(
                config=config,
                dataset=config.dataset,
                from_checkpoint=from_checkpoint,
                auto_device=self.config.auto_device,
            )

            # Train the model
            trainer.train()

            print("\n" + "=" * 60)
            print("  TRAINING COMPLETED!")
            print("=" * 60)
            print(f"\nModels saved in: {self.config.checkpoint_dir}/")
            print("   PyABSA automatically saved the best models")

            # Return checkpoint directory
            return self.config.checkpoint_dir

        except Exception as e:
            print(f"\nError during training: {e}")
            raise

    def _verify_dataset(self):
        """Verify that dataset files exist."""
        dataset_files = [
            os.path.join(self.config.dataset_path, "banche_italiane.train.dat.atepc"),
            os.path.join(self.config.dataset_path, "banche_italiane.valid.dat.atepc"),
            os.path.join(self.config.dataset_path, "banche_italiane.test.dat.atepc"),
        ]

        missing_files = [f for f in dataset_files if not os.path.exists(f)]
        if missing_files:
            raise FileNotFoundError(
                f"Dataset files missing!\n"
                f"Run prepare_dataset.py first.\n"
                f"Missing: {missing_files}"
            )

        print("All dataset files present")

        # Count sentences
        for filepath in dataset_files:
            with open(filepath, "r", encoding="utf-8") as f:
                lines = f.readlines()
                sentences = lines.count("\n")
                print(f"   {os.path.basename(filepath)}: {sentences} sentences")

    def _print_config_summary(self, config):
        """Print configuration summary."""
        print("\nConfiguration summary:")
        print(f"  Model:       {config.pretrained_bert}")
        print(f"  Architecture:  {config.model}")
        print(f"  Epochs:       {config.num_epoch}")
        print(f"  Batch Size:   {config.batch_size}")
        print(f"  Max Seq Len:  {config.max_seq_len}")
        print(f"  Learning Rate:  {config.learning_rate}")
        print(f"  Patience:     {config.patience}")
        print(f"  Seed:         {config.seed}")
        print(f"  Checkpoint Dir: {self.config.checkpoint_dir}")
        print(f"  Inference Dir:  {self.config.inference_dir}")
        print("\n" + "=" * 60 + "\n")
