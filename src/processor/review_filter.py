"""
Review Filtering and Processing Module

Filters short reviews using POS Tagging with spaCy.
Keeps only short reviews that contain at least one NOUN.
Reviews without nouns are generic sentiment only (noise).
"""

import os

import pandas as pd
import spacy
from tqdm import tqdm


def has_noun(text: str, nlp) -> bool:
    """
    Check if text contains at least one noun.

    Args:
        text: Text to analyze
        nlp: spaCy NLP model

    Returns:
        True if contains at least one NOUN, False otherwise
    """
    if not isinstance(text, str):
        return False

    # Grammatical analysis with spaCy
    doc = nlp(text)

    # Look for nouns (NOUN or PROPN)
    for token in doc:
        if token.pos_ in ["NOUN", "PROPN"]:
            return True

    return False


class ReviewFilter:
    """Filter and process reviews for quality and relevance."""

    def __init__(self, spacy_model: str = "it_core_news_sm"):
        """
        Initialize the review filter.

        Args:
            spacy_model: Name of spaCy model to use
        """
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError as exc:
            raise RuntimeError(
                f"Italian spaCy model not found. "
                f"Install with: python -m spacy download {spacy_model}"
            ) from exc

    def filter_short_reviews_with_pos(
        self, input_file: str, output_dir: str, min_words: int = 5
    ) -> pd.DataFrame:
        """
        Filter short reviews using POS tagging.

        Args:
            input_file: CSV with all reviews
            output_dir: Directory to save filtered files
            min_words: Threshold to define "short review"

        Returns:
            Filtered DataFrame
        """
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        print(f"Reading reviews from: {input_file}")
        df = pd.read_csv(input_file)

        # Calculate word count
        df["word_count"] = df["text"].str.split().str.len()

        # Identify short reviews
        short_mask = df["word_count"] < min_words
        total_short = short_mask.sum()

        print("\nInitial statistics:")
        print(f"   Total reviews: {len(df)}")
        print(f"   Short reviews (< {min_words} words): {total_short}")

        # Filter short reviews with POS tagging
        print(f"\nPOS tagging analysis on {total_short} short reviews...")

        short_reviews = df[short_mask].copy()

        # Analyze each short review
        results = []
        for _, row in tqdm(short_reviews.iterrows(), total=len(short_reviews)):
            text = row["text"]
            has_n = has_noun(text, self.nlp)
            results.append(has_n)

        short_reviews["has_noun"] = results

        # Statistics
        keep_count = short_reviews["has_noun"].sum()
        remove_count = total_short - keep_count

        print("\nPOS tagging result:")
        print(f"   With noun (keep):  {keep_count}")
        print(f"   Without noun (remove): {remove_count}")

        # Show examples of removed reviews
        removed = short_reviews[~short_reviews["has_noun"]]
        if not removed.empty:
            removed = removed.sort_values("word_count")
            print("\nExamples of removed reviews (sentiment only):")
            for idx, row in removed.head(5).iterrows():
                print(f"   [{row['word_count']}w] {row['bank']}: \"{row['text']}\"")

        # Show examples of kept reviews
        kept = short_reviews[short_reviews["has_noun"]]
        if not kept.empty:
            kept = kept.sort_values("word_count")
            print("\nExamples of kept reviews (with aspects):")
            for idx, row in kept.head(5).iterrows():
                print(f"   [{row['word_count']}w] {row['bank']}: \"{row['text']}\"")

        # Create final dataset: all long + short with noun
        long_reviews = df[~short_mask]
        short_kept = short_reviews[short_reviews["has_noun"]]
        short_removed = short_reviews[~short_reviews["has_noun"]]

        df_filtered = pd.concat([long_reviews, short_kept], ignore_index=True)

        # Remove temporary columns
        cols_to_drop = ["word_count", "has_noun"]
        df_filtered_clean = df_filtered.drop(columns=cols_to_drop, errors="ignore")
        short_kept_clean = short_kept.drop(columns=cols_to_drop, errors="ignore")
        short_removed_clean = short_removed.drop(columns=cols_to_drop, errors="ignore")

        # Save files
        all_clean_path = os.path.join(output_dir, "all_reviews_clean.csv")
        short_kept_path = os.path.join(output_dir, "short_kept.csv")
        short_removed_path = os.path.join(output_dir, "short_removed.csv")

        df_filtered_clean.to_csv(all_clean_path, index=False, encoding="utf-8")
        short_kept_clean.to_csv(short_kept_path, index=False, encoding="utf-8")
        short_removed_clean.to_csv(short_removed_path, index=False, encoding="utf-8")

        print(f"\n{'='*60}")
        print(f"Files saved in directory: {output_dir}/")
        print(f"{'='*60}")
        print("\nFinal summary:")
        print(f"   Reviews before:          {len(df)}")
        print(f"   Short reviews total:     {total_short}")
        print(f"   - Kept (with noun):      {len(short_kept)}")
        print(f"   - Removed (no noun):     {len(short_removed)}")
        print(f"   Final reviews:           {len(df_filtered)}")

        print("\nFiles created:")
        print(f"   {all_clean_path}        (all clean reviews)")
        print(f"   {short_kept_path}       (short reviews kept)")
        print(f"   {short_removed_path}     (short reviews removed)")

        return df_filtered_clean
