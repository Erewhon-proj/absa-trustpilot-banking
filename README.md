# Italian Banking ABSA

Aspect-Based Sentiment Analysis for Italian bank reviews from Trustpilot.

## Overview

This project provides a complete pipeline for:
1. **Web Scraping**: Extract reviews from Trustpilot for Italian banks
2. **Data Processing**: Filter and clean reviews using POS tagging
3. **AI Labeling**: Automatic aspect extraction using Google Gemini 2.0 Flash
4. **Model Training**: Train PyABSA models on labeled data
5. **Inference**: Predict aspects and sentiments on new text

## Project Structure

```
absa-trustpilot-banking/
├── src/                         # Source code
│   ├── scraper/                 # Web scraping module
│   ├── processor/               # Data processing
│   ├── labeling/                # AI-based labeling
│   ├── trainer/                 # Model training
│   ├── inference/               # Model inference
│   └── evaluation/              # Metrics & evaluation
├── config/                      # Configuration files
│   ├── model_config.yaml        # Model parameters
│   └── prompts/                 # AI prompts for labeling
├── scripts/                     # Pipeline scripts
├── tests/                       # Test suite
├── .github/workflows/           # CI/CD workflows
├── pyproject.toml               # Project dependencies
└── Makefile                     # Build automation
```

## Installation

### Prerequisites
- Python 3.11 (exactly)
- CUDA-capable GPU (recommended)

### Quick Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/absa-trustpilot-banking.git
cd absa-trustpilot-banking
```

2. Create virtual environment:
```bash
make venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
make dev
```

4. Configure environment:
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

5. Install required models:
```bash
# Italian spaCy model for POS tagging
python -m spacy download it_core_news_sm

# Playwright browsers for scraping
playwright install chromium
```

## Usage

### Makefile Commands

```bash
make help        # Show available commands
make venv        # Create virtual environment
make dev         # Install project + dev dependencies
make install     # Install project only
make test        # Run tests with coverage
make lint        # Run code quality checks
make format      # Format code with black and isort
make clean       # Remove temporary files and cache
```

### Complete Pipeline

Run the complete pipeline from scraping to training:

```bash
# 1. Scrape reviews from Trustpilot
python scripts/scrape_reviews.py

# 2. Clean and filter data
python scripts/clean_data.py

# 3. Label aspects with AI
python scripts/label_aspects.py

# 4. Prepare dataset for training
python scripts/prepare_dataset.py

# 5. Train model
python scripts/train_model.py

# 6. Run inference on new data
python scripts/run_inference.py
```

### Individual Components

#### Scrape Reviews
```bash
python scripts/scrape_reviews.py
```

#### Clean Data
```bash
python scripts/clean_data.py
```

#### Label Aspects
```bash
python scripts/label_aspects.py
```

#### Train Model
```bash
python scripts/train_model.py
```

#### Run Inference
```bash
python scripts/run_inference.py
```

## Development

### Running Tests

```bash
# Run all tests
make test

# Run with coverage report
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_scraper.py

# Run with verbose output
pytest -v
```

### Code Quality

```bash
# Run all quality checks
make lint

# Individual tools
black src/ tests/           # Format code
isort src/ tests/           # Sort imports
flake8 src/ tests/          # Check style
mypy src/ tests/            # Type checking
pylint src/ tests/          # Full linting
```

## Configuration

Model and training parameters are configured in:
- `config/model_config.yaml` - Model architecture and training parameters
- `config/prompts/aspect_extraction.txt` - AI prompt for aspect labeling
- `.env` - API keys and environment variables

## License

AGPL-3.0-or-later - see LICENSE.md file for details.
