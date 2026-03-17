"""
Test suite for trainer module.

Follows Quality Development MOC standards:
- AAA pattern (Arrange, Act, Assert)
- Mocking for PyABSA dependencies
- Spying for method call verification
- Parametrization for configuration variants
- Type hinting
- Coverage of training scenarios
"""

import os
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from src.trainer.pyabsa_trainer import PyABSATrainer, TrainingConfig


class TestTrainingConfig:
    """Test suite for TrainingConfig dataclass."""

    def test_config_defaults(self) -> None:
        """Test TrainingConfig default values."""
        # Arrange & Act
        config = TrainingConfig()

        # Assert
        assert config.num_epoch == 10
        assert config.batch_size == 8
        assert config.learning_rate == 2e-5
        assert config.max_seq_len == 256
        assert config.patience == 3
        assert config.dropout == 0.3
        assert config.use_amp is True
        assert config.seed == 42

    @pytest.mark.parametrize(
        "field,value",
        [
            ("num_epoch", 20),
            ("batch_size", 16),
            ("learning_rate", 1e-5),
            ("max_seq_len", 512),
            ("patience", 5),
            ("dropout", 0.5),
        ],
    )
    def test_config_custom_values(self, field: str, value: Any) -> None:
        """Test configuration with custom values."""
        # Arrange & Act
        config = TrainingConfig(**{field: value})

        # Assert
        assert getattr(config, field) == value


class TestPyABSATrainer:
    """Test suite for PyABSATrainer class."""

    def test_trainer_initialization(self, mock_training_config: TrainingConfig) -> None:
        """Test PyABSATrainer initialization."""
        # Arrange & Act
        trainer = PyABSATrainer(mock_training_config)

        # Assert
        assert trainer.config == mock_training_config
        assert os.path.exists(mock_training_config.checkpoint_dir)
        assert os.path.exists(mock_training_config.inference_dir)

    def test_setup_directories(self, mock_training_config: TrainingConfig, tmp_path: Path) -> None:
        """Test directory setup."""
        # Arrange
        config = TrainingConfig(
            checkpoint_dir=str(tmp_path / "checkpoints"), inference_dir=str(tmp_path / "inference")
        )

        # Act
        PyABSATrainer(config)

        # Assert
        assert os.path.exists(config.checkpoint_dir)
        assert os.path.exists(config.inference_dir)

    def test_create_config(self, mock_training_config: TrainingConfig) -> None:
        """Test PyABSA config creation."""
        # Arrange
        trainer = PyABSATrainer(mock_training_config)

        # Act
        config = trainer._create_config()

        # Assert
        assert config.pretrained_bert == mock_training_config.pretrained_bert
        assert config.dataset == mock_training_config.dataset_path
        assert config.num_epoch == mock_training_config.num_epoch
        assert config.batch_size == mock_training_config.batch_size
        assert config.learning_rate == mock_training_config.learning_rate
        assert config.max_seq_len == mock_training_config.max_seq_len

    @pytest.mark.parametrize(
        "num_epoch,batch_size,lr",
        [
            (5, 4, 1e-5),
            (15, 16, 3e-5),
            (20, 32, 5e-5),
        ],
    )
    def test_create_config_with_various_parameters(
        self, num_epoch: int, batch_size: int, lr: float, tmp_path: Path
    ) -> None:
        """Test config creation with various parameter combinations."""
        # Arrange
        config = TrainingConfig(
            dataset_path=str(tmp_path / "dataset"),
            num_epoch=num_epoch,
            batch_size=batch_size,
            learning_rate=lr,
        )
        trainer = PyABSATrainer(config)

        # Act
        pyabsa_config = trainer._create_config()

        # Assert
        assert pyabsa_config.num_epoch == num_epoch
        assert pyabsa_config.batch_size == batch_size
        assert pyabsa_config.learning_rate == lr

    def test_verify_dataset_files_exist(
        self, mock_training_config: TrainingConfig, tmp_path: Path
    ) -> None:
        """Test dataset verification when files exist."""
        # Arrange
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        # Create test files
        for split in ["train", "valid", "test"]:
            (dataset_dir / f"banche_italiane.{split}.dat.atepc").write_text("test")

        config = TrainingConfig(dataset_path=str(dataset_dir))
        trainer = PyABSATrainer(config)

        # Act & Assert - should not raise exception
        trainer._verify_dataset()

    def test_verify_dataset_missing_files(
        self, mock_training_config: TrainingConfig, tmp_path: Path
    ) -> None:
        """Test dataset verification with missing files."""
        # Arrange
        dataset_dir = tmp_path / "empty_dataset"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        config = TrainingConfig(dataset_path=str(dataset_dir))
        trainer = PyABSATrainer(config)

        # Act & Assert
        with pytest.raises(FileNotFoundError) as exc_info:
            trainer._verify_dataset()

        assert "Dataset files missing" in str(exc_info.value)

    def test_print_config_summary(self, mock_training_config: TrainingConfig, capsys) -> None:
        """Test configuration summary printing."""
        # Arrange
        trainer = PyABSATrainer(mock_training_config)

        # Act
        trainer._print_config_summary(trainer._create_config())

        # Assert
        captured = capsys.readouterr()
        assert "dbmdz/bert-base-italian-xxl-cased" in captured.out or "Model:" in captured.out
        assert str(mock_training_config.num_epoch) in captured.out
        assert str(mock_training_config.batch_size) in captured.out

    def test_train_success(
        self, mock_training_config: TrainingConfig, tmp_path: Path, mocker
    ) -> None:
        """Test successful training execution."""
        # Arrange
        # Create dataset files
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        for split in ["train", "valid", "test"]:
            (dataset_dir / f"banche_italiane.{split}.dat.atepc").write_text("test")

        config = TrainingConfig(dataset_path=str(dataset_dir))
        trainer = PyABSATrainer(config)

        # Mock PyABSA trainer
        mock_trainer = Mock()
        mock_trainer.train.return_value = None

        with patch("src.trainer.pyabsa_trainer.ATEPC.ATEPCTrainer", return_value=mock_trainer):
            # Act
            result = trainer.train()

            # Assert
            assert result is not None
            assert mock_trainer.train.called

    def test_train_from_checkpoint(
        self, mock_training_config: TrainingConfig, tmp_path: Path, mocker
    ) -> None:
        """Test training resumption from checkpoint."""
        # Arrange
        # Create dataset files
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        for split in ["train", "valid", "test"]:
            (dataset_dir / f"banche_italiane.{split}.dat.atepc").write_text("test")

        checkpoint_path = tmp_path / "checkpoint"
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        config = TrainingConfig(dataset_path=str(dataset_dir))
        trainer = PyABSATrainer(config)

        # Mock PyABSA trainer
        mock_trainer = Mock()
        mock_trainer.train.return_value = None

        with patch("src.trainer.pyabsa_trainer.ATEPC.ATEPCTrainer", return_value=mock_trainer):
            # Act
            result = trainer.train(from_checkpoint=str(checkpoint_path))

            # Assert
            assert result is not None

    def test_train_with_exception(
        self, mock_training_config: TrainingConfig, tmp_path: Path
    ) -> None:
        """Test training with exception handling."""
        # Arrange
        # Create dataset files
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        for split in ["train", "valid", "test"]:
            (dataset_dir / f"banche_italiane.{split}.dat.atepc").write_text("test")

        config = TrainingConfig(dataset_path=str(dataset_dir))
        trainer = PyABSATrainer(config)

        # Mock PyABSA trainer to raise exception
        with patch(
            "src.trainer.pyabsa_trainer.ATEPC.ATEPCTrainer",
            side_effect=Exception("Training failed"),
        ):
            # Act & Assert
            with pytest.raises(Exception) as exc_info:
                trainer.train()

            assert "Training failed" in str(exc_info.value)


class TestTrainingConfigLCF:
    """Test suite for LCF-specific configuration."""

    @pytest.mark.parametrize(
        "lcf,srd,window",
        [
            ("cdw", 3, "lr"),
            ("cdm", 5, "sr"),
            ("cfw", 2, "lr"),
        ],
    )
    def test_lcf_configuration(self, lcf: str, srd: int, window: str) -> None:
        """Test LCF configuration parameters."""
        # Arrange & Act
        config = TrainingConfig(lcf=lcf, srd=srd, window=window)

        # Assert
        assert config.lcf == lcf
        assert config.srd == srd
        assert config.window == window

    def test_lcf_applied_in_pyabsa_config(self, tmp_path: Path) -> None:
        """Test that LCF parameters are applied to PyABSA config."""
        # Arrange
        config = TrainingConfig(
            dataset_path=str(tmp_path / "dataset"), lcf="cdw", srd=5, window="sr"
        )
        trainer = PyABSATrainer(config)

        # Act
        pyabsa_config = trainer._create_config()

        # Assert
        assert pyabsa_config.lcf == "cdw"
        assert pyabsa_config.SRD == 5
        assert pyabsa_config.window == "sr"


class TestTrainingOptimization:
    """Test suite for training optimization features."""

    def test_gradient_accumulation(self, tmp_path: Path) -> None:
        """Test gradient accumulation configuration."""
        # Arrange & Act
        config = TrainingConfig(
            dataset_path=str(tmp_path / "dataset"), gradient_accumulation_steps=4
        )

        # Assert
        assert config.gradient_accumulation_steps == 4

    def test_amp_enabled(self, tmp_path: Path) -> None:
        """Test AMP (Automatic Mixed Precision) enabled."""
        # Arrange & Act
        config = TrainingConfig(dataset_path=str(tmp_path / "dataset"), use_amp=True)

        # Assert
        assert config.use_amp is True

    def test_warmup_steps(self, tmp_path: Path) -> None:
        """Test warmup steps configuration."""
        # Arrange & Act
        config = TrainingConfig(dataset_path=str(tmp_path / "dataset"), warmup_steps=100)

        # Assert
        assert config.warmup_steps == 100

    @pytest.mark.parametrize(
        "warmup,patience",
        [
            (0, 0),
            (50, 3),
            (100, 5),
        ],
    )
    def test_scheduler_parameters(self, warmup: int, patience: int, tmp_path: Path) -> None:
        """Test scheduler-related parameters."""
        # Arrange & Act
        config = TrainingConfig(
            dataset_path=str(tmp_path / "dataset"), warmup_steps=warmup, patience=patience
        )
        trainer = PyABSATrainer(config)
        pyabsa_config = trainer._create_config()

        # Assert
        assert pyabsa_config.warmup_steps == warmup
        assert pyabsa_config.patience == patience
