"""
ABSATrustpilotBanking - Aspect-Based Sentiment Analysis for Italian Bank Reviews

A comprehensive pipeline for scraping, processing, labeling, and training
ABSA models on Trustpilot reviews of Italian banks.
"""

from src.evaluation import ModelEvaluator
from src.inference import ABSAPredictor
from src.labeling import GeminiLabeler
from src.processor import ReviewFilter
from src.scraper import TrustpilotScraper
from src.trainer import PyABSATrainer

__all__ = [
    "TrustpilotScraper",
    "ReviewFilter",
    "GeminiLabeler",
    "PyABSATrainer",
    "ABSAPredictor",
    "ModelEvaluator",
]
