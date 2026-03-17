"""
Gemini AI Client for Aspect-Based Sentiment Analysis Labeling

Uses Google Gemini 2.0 Flash for aspect extraction and sentiment labeling
of Italian bank reviews.
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import google.generativeai as genai
import pandas as pd
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class LabelingConfig:
    """Configuration for Gemini labeling."""

    api_key: str
    model_name: str = "gemini-2.0-flash"
    temperature: float = 0.1
    max_output_tokens: int = 1000
    timeout: int = 30
    save_every: int = 100
    checkpoint_file: str = "labeling_checkpoint.json"

    # Pricing (per 1M tokens)
    input_cost_per_1m_tokens: float = 0.075  # USD
    output_cost_per_1m_tokens: float = 0.30  # USD


# Aspect categories for Italian banking domain
CATEGORIES = [
    "Customer Support & Staff",
    "App & Digital Platform",
    "Fees & Costs",
    "Account & Payments",
    "Security & Trust",
    "Investments & Trading",
    "Loans & Credit",
]

# Schema definition for structured output
ASPECT_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "term": {
                "type": "STRING",
                "description": "Exact copy of text or null if implicit",
                "nullable": True,
            },
            "category": {"type": "STRING", "enum": CATEGORIES},
            "sentiment": {"type": "STRING", "enum": ["Positive", "Negative", "Neutral"]},
        },
        "required": ["term", "category", "sentiment"],
    },
}


class GeminiLabeler:
    """AI-powered aspect labeler using Gemini 2.0 Flash."""

    def __init__(self, config: LabelingConfig):
        """
        Initialize the Gemini labeler.

        Args:
            config: Labeling configuration
        """
        self.config = config
        genai.configure(api_key=config.api_key)
        self.client = genai.GenerativeModel(config.model_name)

        # Metrics
        self.api_calls = 0
        self.success_count = 0
        self.error_count = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

        # Detailed metrics
        self.skipped_count = 0
        self.json_error_count = 0
        self.validation_error_count = 0
        self.api_error_count = 0
        self.hallucination_count = 0

        # Distributions
        self.categories_distribution = {cat: 0 for cat in CATEGORIES}
        self.sentiment_distribution = {"Positive": 0, "Negative": 0, "Neutral": 0}
        self.aspects_per_review: List[int] = []
        self.total_aspects_extracted = 0

        # Load system prompt
        self.system_prompt = self._load_system_prompt()

    def _load_system_prompt(self) -> str:
        """Load system prompt from config file."""
        prompt_path = (
            Path(__file__).parent.parent.parent / "config" / "prompts" / "aspect_extraction.txt"
        )
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            logger.warning(f"Prompt file not found: {prompt_path}")
            return ""

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count (1 token ≈ 4 characters for Italian)."""
        return len(text) // 4

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> Tuple[float, float, float]:
        """
        Calculate cost in USD based on tokens consumed.

        Returns:
            Tuple of (total_cost, input_cost, output_cost)
        """
        input_cost = (input_tokens / 1_000_000) * self.config.input_cost_per_1m_tokens
        output_cost = (output_tokens / 1_000_000) * self.config.output_cost_per_1m_tokens
        return input_cost + output_cost, input_cost, output_cost

    def call_gemini_with_retry(self, text: str, max_retries: int = 3) -> Optional[str]:
        """
        Call Gemini API with retry logic and exponential backoff.

        Args:
            text: Text to analyze
            max_retries: Maximum number of retries

        Returns:
            JSON response or None if all retries fail
        """
        prompt = f"{self.system_prompt}\n\nTesto: {text}"
        input_tokens_est = self.estimate_tokens(prompt)

        for attempt in range(max_retries):
            try:
                self.api_calls += 1

                # Generate content using the current API
                generation_config = genai.GenerationConfig(
                    temperature=self.config.temperature,
                    max_output_tokens=self.config.max_output_tokens,
                )

                response = self.client.generate_content(
                    contents=prompt,
                    generation_config=generation_config,
                )

                response_text = response.text

                # Extract token usage from response
                if hasattr(response, "usage_metadata") and response.usage_metadata:
                    input_tokens = (
                        getattr(response.usage_metadata, "prompt_token_count", None)
                        or input_tokens_est
                    )
                    output_tokens = (
                        getattr(response.usage_metadata, "candidates_token_count", None)
                        or getattr(response.usage_metadata, "output_token_count", None)
                        or self.estimate_tokens(response_text)
                    )
                else:
                    # Fallback to estimation if usage_metadata not available
                    input_tokens = input_tokens_est
                    output_tokens = self.estimate_tokens(response_text)

                self.total_input_tokens += input_tokens
                self.total_output_tokens += output_tokens

                call_cost, _, _ = self.calculate_cost(input_tokens, output_tokens)

                logger.info(
                    f"[SUCCESS] API call #{self.api_calls} | Tokens In: {input_tokens:,} Out: {output_tokens:,} | Cost: ${call_cost:.6f}"
                )

                return response_text.strip()

            except Exception as e:
                wait_time = (2**attempt) * 2  # 2, 4, 8 seconds
                logger.warning(
                    f"[WARNING] Attempt {attempt + 1}/{max_retries} failed: {e}. Retry in {wait_time}s..."
                )

                if attempt < max_retries - 1:
                    time.sleep(wait_time)
                else:
                    logger.error(f"[ERROR] All attempts failed for text: {text[:50]}...")
                    self.api_error_count += 1
                    raise

        return None

    def inject_tags(self, text: str, labels_json: str) -> Tuple[Optional[str], List[str]]:
        """
        Inject $T$ tags in original text based on LLM JSON output.

        Args:
            text: Original review text
            labels_json: JSON string with aspect labels

        Returns:
            Tuple of (annotated_text, aspect_list)
        """
        try:
            aspects = json.loads(labels_json)
        except json.JSONDecodeError as e:
            logger.error(f"[ERROR] Invalid JSON: {e}")
            self.json_error_count += 1
            return None, []
        except Exception as e:
            logger.error(f"[ERROR] JSON parsing error: {e}")
            self.json_error_count += 1
            return None, []

        # Validate JSON structure
        if not isinstance(aspects, list):
            logger.error(f"[ERROR] JSON is not a list: {type(aspects)}")
            self.validation_error_count += 1
            return None, []

        annotated_text = text
        final_aspects = []

        for asp in aspects:
            # Validate required fields
            if not all(k in asp for k in ["term", "category", "sentiment"]):
                logger.warning(f"[WARNING] Malformed aspect: {asp}")
                self.validation_error_count += 1
                continue

            term = asp.get("term")

            # Validate sentiment
            if asp["sentiment"] not in ["Positive", "Negative", "Neutral"]:
                logger.warning(f"[WARNING] Invalid sentiment: {asp['sentiment']}")
                self.validation_error_count += 1
                continue

            # --- LITERAL VALIDATION (ANTI-HALLUCINATION) ---
            if term:
                # Check if term is present exactly in original text
                if term in text:
                    # Replacement to avoid problems with multiple occurrences
                    try:
                        tagged_term = f"$T${term}$T$"
                        annotated_text = annotated_text.replace(term, tagged_term, 1)
                        final_aspects.append(f"{term}:{asp['category']}:{asp['sentiment']}")
                    except Exception as e:
                        logger.error(f"[ERROR] Tag injection error for '{term}': {e}")
                else:
                    # Try a "clean" version (without extra spaces)
                    term_clean = term.strip()
                    if term_clean in text:
                        try:
                            tagged_term = f"$T${term_clean}$T$"
                            annotated_text = annotated_text.replace(term_clean, tagged_term, 1)
                            final_aspects.append(
                                f"{term_clean}:{asp['category']}:{asp['sentiment']}"
                            )
                        except Exception as e:
                            logger.error(f"[ERROR] Tag injection error for '{term_clean}': {e}")
                    else:
                        self.hallucination_count += 1
                        logger.warning(f"[SKIP] Term '{term}' not found in text (hallucination)")

        # --- DEDUPLICATION ---
        # Keep only first occurrence of each term
        seen_terms = set()
        deduplicated_aspects = []
        for aspect_str in final_aspects:
            term = aspect_str.split(":")[0]
            if term not in seen_terms:
                seen_terms.add(term)
                deduplicated_aspects.append(aspect_str)

        if not deduplicated_aspects:
            logger.warning("[WARNING] No valid aspects found")

        return annotated_text, deduplicated_aspects

    def label_reviews(
        self, input_file: str, output_file: str, resume_from_checkpoint: bool = True
    ) -> Dict:
        """
        Label all reviews in a CSV file with aspect extraction.

        Args:
            input_file: Path to input CSV file
            output_file: Path to output CSV file
            resume_from_checkpoint: Whether to resume from checkpoint

        Returns:
            Dictionary with final statistics
        """
        # Load dataset
        try:
            df = pd.read_csv(input_file)
        except FileNotFoundError:
            logger.error(f"[ERROR] File {input_file} not found!")
            raise

        results = []
        start_time = time.time()
        total_rows = len(df)

        logger.info(f"[INFO] Dataset loaded: {total_rows} rows")
        logger.info("[INFO] Starting labeling process...")

        # Load checkpoint if exists
        start_idx = 0
        if resume_from_checkpoint:
            checkpoint = self._load_checkpoint()
            if checkpoint:
                start_idx = checkpoint["last_index"] + 1
                results = checkpoint["results"]
                self._restore_metrics(checkpoint["metrics"])
                logger.info(f"[CHECKPOINT] Resuming from row {start_idx+1}/{total_rows}")

        # Process each review
        for idx in range(start_idx, total_rows):
            row = df.iloc[idx]
            text = row["text"]
            logger.info(
                f"[INFO] Processing row {idx+1}/{total_rows} ({(idx+1)/total_rows*100:.1f}%)..."
            )

            try:
                # Call Gemini with retry
                clean_json = self.call_gemini_with_retry(text)

                # Inject tags
                tagged_text, aspect_list = self.inject_tags(text, clean_json)

                if tagged_text and aspect_list:
                    # Format for PyABSA
                    pyabsa_line = f"{tagged_text} ==== {', '.join(aspect_list)}"
                    results.append(pyabsa_line)
                    self.success_count += 1

                    # Update aspect metrics
                    num_aspects = len(aspect_list)
                    self.aspects_per_review.append(num_aspects)
                    self.total_aspects_extracted += num_aspects
                    logger.info(f"[SUCCESS] Row {idx+1} completed: {num_aspects} aspects found")

                    # Analyze aspects for statistics
                    for aspect_str in aspect_list:
                        parts = aspect_str.split(":")
                        if len(parts) >= 3:
                            category = parts[1]
                            sentiment = parts[2]

                            # Update distributions
                            if category in self.categories_distribution:
                                self.categories_distribution[category] += 1
                            if sentiment in self.sentiment_distribution:
                                self.sentiment_distribution[sentiment] += 1
                else:
                    results.append("SKIPPED (No valid aspects found)")
                    self.skipped_count += 1
                    logger.warning(f"[WARNING] Row {idx+1} skipped: no valid aspects")

            except json.JSONDecodeError as e:
                self.json_error_count += 1
                self.error_count += 1
                logger.error(f"[ERROR] JSON parsing row {idx+1}: {str(e)}")
                results.append(f"ERROR: JSON parsing - {str(e)}")

            except Exception as e:
                self.error_count += 1
                self.api_error_count += 1
                logger.error(f"[ERROR] Row {idx+1}: {str(e)}")
                results.append(f"ERROR: {str(e)}")

            # Progressive save
            if (idx + 1) % self.config.save_every == 0:
                df_with_results = df.copy()
                df_with_results["pyabsa_format"] = results + [""] * (len(df) - len(results))
                df_with_results.to_csv(output_file, index=False)
                logger.info(f"[SAVE] Intermediate save at row {idx+1}")

                # Save checkpoint
                self._save_checkpoint(idx, results)

            # Rate limiting
            time.sleep(1.5)

        # Final save
        df["pyabsa_format"] = results
        df.to_csv(output_file, index=False)

        # Final checkpoint
        self._save_checkpoint(len(df) - 1, results)

        # Calculate elapsed time
        elapsed_time = time.time() - start_time

        # Clear checkpoint after successful completion
        self._clear_checkpoint()

        return self._generate_final_report(total_rows, elapsed_time)

    def _save_checkpoint(self, idx: int, results: List[str]):
        """Save process state for resuming."""
        checkpoint = {
            "last_index": idx,
            "results": results,
            "metrics": {
                "success_count": self.success_count,
                "error_count": self.error_count,
                "skipped_count": self.skipped_count,
                "categories_distribution": self.categories_distribution,
                "sentiment_distribution": self.sentiment_distribution,
                "aspects_per_review": self.aspects_per_review,
                "total_aspects_extracted": self.total_aspects_extracted,
                "api_calls": self.api_calls,
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
            },
            "timestamp": datetime.now().isoformat(),
        }

        with open(self.config.checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, indent=2)

        logger.info(f"[CHECKPOINT] Saved state at index {idx+1}")

    def _load_checkpoint(self) -> Optional[Dict]:
        """Load process state from checkpoint."""
        if not os.path.exists(self.config.checkpoint_file):
            return None

        try:
            with open(self.config.checkpoint_file, "r", encoding="utf-8") as f:
                checkpoint = json.load(f)

            logger.info(f"[CHECKPOINT] Found checkpoint from {checkpoint['timestamp']}")
            return checkpoint
        except Exception as e:
            logger.error(f"[CHECKPOINT] Error loading checkpoint: {e}")
            return None

    def _restore_metrics(self, metrics: Dict):
        """Restore metrics from checkpoint."""
        self.success_count = metrics["success_count"]
        self.error_count = metrics["error_count"]
        self.skipped_count = metrics["skipped_count"]
        self.categories_distribution = metrics["categories_distribution"]
        self.sentiment_distribution = metrics["sentiment_distribution"]
        self.aspects_per_review = metrics["aspects_per_review"]
        self.total_aspects_extracted = metrics["total_aspects_extracted"]
        self.api_calls = metrics["api_calls"]
        self.total_input_tokens = metrics["total_input_tokens"]
        self.total_output_tokens = metrics["total_output_tokens"]

    def _clear_checkpoint(self):
        """Remove checkpoint file after successful completion."""
        if os.path.exists(self.config.checkpoint_file):
            os.remove(self.config.checkpoint_file)
            logger.info("[CHECKPOINT] Removed checkpoint (successful completion)")

    def _generate_final_report(self, total_rows: int, elapsed_time: float) -> Dict:
        """Generate final report with all statistics."""
        total_cost, _, _ = self.calculate_cost(self.total_input_tokens, self.total_output_tokens)

        report = {
            "total_rows": total_rows,
            "success_count": self.success_count,
            "error_count": self.error_count,
            "skipped_count": self.skipped_count,
            "elapsed_time_minutes": elapsed_time / 60,
            "api_calls": self.api_calls,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_cost_usd": total_cost,
            "avg_cost_per_row": total_cost / max(self.success_count, 1),
            "total_aspects_extracted": self.total_aspects_extracted,
            "avg_aspects_per_review": self.total_aspects_extracted / max(self.success_count, 1),
            "categories_distribution": self.categories_distribution,
            "sentiment_distribution": self.sentiment_distribution,
        }

        return report
