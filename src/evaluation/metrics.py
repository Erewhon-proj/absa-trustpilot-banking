"""
Model Evaluation and Metrics Module

Calculate quantitative metrics (Accuracy, F1-Score, Precision, Recall)
on test dataset with ground truth for academic papers.
"""

import warnings
from typing import Dict, List, Tuple

from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")


def load_test_data_with_labels(test_file: str) -> Tuple[List[str], List[Dict]]:
    """
    Load test file and return sentences and labels (ground truth).
    Format .dat.atepc: word tag sentiment

    Args:
        test_file: Path to test file

    Returns:
        Tuple of (sentences, labels)
    """
    print(f"Loading test data with labels from: {test_file}")

    sentences = []
    labels = []

    current_sentence: List[str] = []
    current_aspects: List[str] = []
    current_sentiments: List[str] = []
    current_aspect_words: List[str] = []
    current_sentiment = None

    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:  # Empty line = end of sentence
                if current_sentence:
                    # Close last aspect if sentence ends abruptly
                    if current_aspect_words:
                        current_aspects.append(" ".join(current_aspect_words))
                        current_sentiments.append(current_sentiment)

                    sentences.append(" ".join(current_sentence))
                    labels.append({"aspects": current_aspects, "sentiments": current_sentiments})

                    # Reset
                    current_sentence = []
                    current_aspects = []
                    current_sentiments = []
                    current_aspect_words = []
                    current_sentiment = None
            else:
                parts = line.split()
                if len(parts) >= 3:
                    word, tag, sentiment = parts[0], parts[1], parts[2]
                    current_sentence.append(word)

                    # Handle BIO tags for aspects
                    if tag == "B-ASP":
                        # Save previous aspect if exists
                        if current_aspect_words:
                            current_aspects.append(" ".join(current_aspect_words))
                            current_sentiments.append(current_sentiment)

                        # New aspect
                        current_aspect_words = [word]
                        current_sentiment = sentiment
                    elif tag == "I-ASP":
                        # Aspect continuation
                        current_aspect_words.append(word)
                    elif tag == "O" and current_aspect_words:
                        # End of aspect
                        current_aspects.append(" ".join(current_aspect_words))
                        current_sentiments.append(current_sentiment)
                        current_aspect_words = []
                        current_sentiment = None

        # Last sentence
        if current_sentence:
            if current_aspect_words:
                current_aspects.append(" ".join(current_aspect_words))
                current_sentiments.append(current_sentiment)

            sentences.append(" ".join(current_sentence))
            labels.append({"aspects": current_aspects, "sentiments": current_sentiments})

    print(
        f"Loaded {len(sentences)} sentences with {sum(len(l['aspects']) for l in labels)} total aspects (Ground Truth)"
    )
    return sentences, labels


def calculate_ate_metrics(
    true_aspects_list: List[List[str]], pred_aspects_list: List[List[str]]
) -> Dict[str, float]:
    """
    Calculate metrics for Aspect Term Extraction (ATE).
    Verifies extractions sentence by sentence (not global bag-of-words).
    Normalizes to lowercase for robust comparisons.

    Args:
        true_aspects_list: List of ground truth aspect lists
        pred_aspects_list: List of predicted aspect lists

    Returns:
        Dictionary with precision, recall, and f1
    """
    tp = 0  # True Positive
    fp = 0  # False Positive
    fn = 0  # False Negative

    for true_aspects, pred_aspects in zip(true_aspects_list, pred_aspects_list):
        # Normalize to lowercase for robust comparison
        t_set = set(a.lower() for a in true_aspects)
        p_set = set(a.lower() for a in pred_aspects)

        tp += len(t_set & p_set)  # Correctly found aspects
        fp += len(p_set - t_set)  # Predicted but not present
        fn += len(t_set - p_set)  # Present but not found

    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return {"precision": precision, "recall": recall, "f1": f1}


def calculate_apc_metrics(
    true_sentiments_list: List[List[str]],
    pred_sentiments_list: List[List[str]],
    true_aspects_list: List[List[str]],
    pred_aspects_list: List[List[str]],
) -> Dict[str, float]:
    """
    Calculate metrics for Aspect Polarity Classification (APC).
    Considers only aspects that were correctly extracted.
    Uses numeric values directly without conversions.

    Args:
        true_sentiments_list: List of ground truth sentiment lists
        pred_sentiments_list: List of predicted sentiment lists
        true_aspects_list: List of ground truth aspect lists
        pred_aspects_list: List of predicted aspect lists

    Returns:
        Dictionary with accuracy, f1_macro, and f1_weighted
    """
    y_true = []
    y_pred = []

    for t_sents, p_sents, t_asps, p_asps in zip(
        true_sentiments_list, pred_sentiments_list, true_aspects_list, pred_aspects_list
    ):
        # Find aspects that match exactly (case-insensitive)
        matched_pred_indices = set()

        for ta, ts in zip(t_asps, t_sents):
            for i, (pa, ps) in enumerate(zip(p_asps, p_sents)):
                # If model found this exact aspect, evaluate sentiment
                if ta.lower() == pa.lower() and i not in matched_pred_indices:
                    y_true.append(ts)
                    y_pred.append(ps)
                    matched_pred_indices.add(i)
                    break

    if not y_true:
        return {"accuracy": 0, "f1_macro": 0, "f1_weighted": 0}

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    return {"accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_weighted}


class ModelEvaluator:
    """Evaluate trained ABSA models on test datasets."""

    def __init__(self, checkpoint_path: str):
        """
        Initialize the evaluator.

        Args:
            checkpoint_path: Path to model checkpoint
        """
        from pyabsa import AspectTermExtraction as ATEPC

        self.checkpoint_path = checkpoint_path
        self.extractor = ATEPC.AspectExtractor(checkpoint=checkpoint_path, auto_device=True)

    def evaluate(self, test_file: str) -> Dict:
        """
        Evaluate model on test dataset.

        Args:
            test_file: Path to test file

        Returns:
            Dictionary with all metrics
        """
        print("=" * 80)
        print("  QUANTITATIVE MODEL EVALUATION - Metrics for Papers")
        print("=" * 80)

        # Load test data
        test_sentences, ground_truth = load_test_data_with_labels(test_file)

        # Run predictions
        print(f"\nRunning predictions on {len(test_sentences)} sentences...")
        print("(This may take time...)\n")

        predictions = self.extractor.batch_predict(
            target_file=test_sentences, pred_sentiment=True, print_result=False, save_result=False
        )

        # Extract predicted results
        pred_aspects_list = []
        pred_sentiments_list = []

        for pred in predictions:
            aspects = pred.get("aspect", [])
            sentiments = pred.get("sentiment", [])
            pred_aspects_list.append(aspects)
            pred_sentiments_list.append(sentiments)

        # Ground truth
        true_aspects_list = [gt["aspects"] for gt in ground_truth]
        true_sentiments_list = [gt["sentiments"] for gt in ground_truth]

        # Calculate ATE metrics
        print("\n" + "=" * 80)
        print("  ASPECT TERM EXTRACTION (ATE) METRICS")
        print("=" * 80)
        ate_metrics = calculate_ate_metrics(true_aspects_list, pred_aspects_list)

        print("\nATE Results:")
        print(
            f"   Precision:  {ate_metrics['precision']:.4f} ({ate_metrics['precision']*100:.2f}%)"
        )
        print(f"   Recall:     {ate_metrics['recall']:.4f} ({ate_metrics['recall']*100:.2f}%)")
        print(f"   F1-Score:   {ate_metrics['f1']:.4f} ({ate_metrics['f1']*100:.2f}%)")

        # Calculate APC metrics
        print("\n" + "=" * 80)
        print("  ASPECT POLARITY CLASSIFICATION (APC) METRICS")
        print("=" * 80)
        apc_metrics = calculate_apc_metrics(
            true_sentiments_list, pred_sentiments_list, true_aspects_list, pred_aspects_list
        )

        print("\nAPC Results:")
        print(
            f"   Accuracy:       {apc_metrics['accuracy']:.4f} ({apc_metrics['accuracy']*100:.2f}%)"
        )
        print(
            f"   Macro F1-Score: {apc_metrics['f1_macro']:.4f} ({apc_metrics['f1_macro']*100:.2f}%)"
        )
        print(
            f"   Weighted F1:    {apc_metrics['f1_weighted']:.4f} ({apc_metrics['f1_weighted']*100:.2f}%)"
        )

        # Summary table for papers
        print("\n" + "=" * 80)
        print("  SUMMARY TABLE FOR PAPERS")
        print("=" * 80)
        print(f"\n{'Model':<30} {'Task':<35} {'Metric':<20} {'Score':<10}")
        print("-" * 95)

        model_name = "BERT-Italian (LCF-CDW) - Best Model"
        print(
            f"{model_name:<30} {'Aspect Extraction (ATE)':<35} {'F1-Score':<20} {ate_metrics['f1']*100:>6.2f}%"
        )
        print(
            f"{model_name:<30} {'Sentiment Classification (APC)':<35} {'Accuracy':<20} {apc_metrics['accuracy']*100:>6.2f}%"
        )
        print(
            f"{model_name:<30} {'Sentiment Classification (APC)':<35} {'Macro-F1':<20} {apc_metrics['f1_macro']*100:>6.2f}%"
        )

        # Return all metrics
        return {"ate": ate_metrics, "apc": apc_metrics}

    def destroy(self):
        """Clean up resources."""
        if hasattr(self, "extractor"):
            self.extractor.destroy()
