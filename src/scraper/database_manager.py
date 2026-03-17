"""
Database Manager for Review Tracking

Manages SQLite database for:
- Tracking already downloaded reviews (hash tracking)
- Avoiding duplicates during scraping
- Saving persistent state between runs
"""

import csv
import hashlib
import logging
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


class ReviewDatabase:
    """Manage SQLite database for reviews with optimized batch transactions."""

    # Batch size for auto-flush (20 ≈ 1 Trustpilot page)
    BATCH_SIZE = 20

    def __init__(self, db_path: str = "scraping_state.db"):
        """
        Initialize the database.

        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = db_path
        self.conn: Optional[sqlite3.Connection] = None
        self._buffer: List[Tuple] = []  # Buffer for batch insert
        self._buffer_size = 0
        self._in_transaction = False
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA foreign_keys = ON")

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hash TEXT UNIQUE NOT NULL,
                bank TEXT NOT NULL,
                rating INTEGER,
                date TEXT,
                title TEXT,
                text TEXT NOT NULL,
                scraped_at TEXT NOT NULL,
                UNIQUE(hash)
            )
        """)

        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_hash ON reviews(hash);
        """)

        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_bank ON reviews(bank);
        """)

        self.conn.commit()
        logger.info(f"Database initialized: {self.db_path}")

    def is_duplicate(self, text: str) -> bool:
        """
        Check if a review is a duplicate using hash.

        Args:
            text: Review text

        Returns:
            True if duplicate, False otherwise
        """
        text_hash = self._compute_hash(text)

        # Check buffer first
        for buffered_review in self._buffer:
            if buffered_review[0] == text_hash:  # First element is hash
                return True

        # Check database
        cursor = self.conn.execute("SELECT 1 FROM reviews WHERE hash = ? LIMIT 1", (text_hash,))

        return cursor.fetchone() is not None

    def _begin_transaction(self):
        """Begin a transaction if not already active."""
        if not self._in_transaction:
            self.conn.execute("BEGIN TRANSACTION")
            self._in_transaction = True

    def _commit_transaction(self):
        """Commit the active transaction."""
        if self._in_transaction:
            self.conn.commit()
            self._in_transaction = False

    def _flush_buffer(self) -> int:
        """
        Flush buffer with batch insert.

        Returns:
            Number of reviews inserted
        """
        if not self._buffer:
            return 0

        self._begin_transaction()

        inserted = 0
        for review_data in self._buffer:
            try:
                self.conn.execute(
                    """
                    INSERT OR IGNORE INTO reviews (hash, bank, rating, date, title, text, scraped_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                    review_data,
                )
                inserted += 1
            except sqlite3.Error as e:
                logger.debug(f"Insert error: {e}")

        self._commit_transaction()
        self._buffer.clear()
        self._buffer_size = 0

        return inserted

    def add_review(self, review: Dict) -> bool:
        """
        Add a review to the database with optimized batch buffer.

        Args:
            review: Dictionary with keys bank, rating, date, title, text

        Returns:
            True if inserted (or in buffer), False if duplicate or error
        """
        if not review.get("text"):
            return False

        text_hash = self._compute_hash(review["text"])

        # DUPLICATE CHECK - check buffer first
        for buffered_review in self._buffer:
            if buffered_review[0] == text_hash:  # First element is hash
                logger.debug(f"Duplicate review in buffer (hash: {text_hash[:8]}...)")
                return False  # DUPLICATE in buffer!

        # Check database
        cursor = self.conn.execute("SELECT 1 FROM reviews WHERE hash = ? LIMIT 1", (text_hash,))

        if cursor.fetchone() is not None:
            logger.debug(f"Duplicate review in database (hash: {text_hash[:8]}...)")
            return False  # DUPLICATE in database!

        scraped_at = datetime.now().isoformat()

        # Add to buffer (only if not duplicate)
        self._buffer.append(
            (
                text_hash,
                review.get("bank", ""),
                review.get("rating"),
                review.get("date", ""),
                review.get("title", ""),
                review["text"],
                scraped_at,
            )
        )
        self._buffer_size += 1

        # Auto-flush when reaching BATCH_SIZE
        if self._buffer_size >= self.BATCH_SIZE:
            self._flush_buffer()

        return True

    def add_reviews_batch(self, reviews: List[Dict]) -> int:
        """
        Add multiple reviews in batch with optimized executemany.

        Args:
            reviews: List of review dictionaries

        Returns:
            Number of reviews inserted
        """
        if not reviews:
            return 0

        # First flush existing buffer
        self._flush_buffer()

        # Prepare data for batch insert
        data = []
        for review in reviews:
            if not review.get("text"):
                continue

            text_hash = self._compute_hash(review["text"])
            scraped_at = datetime.now().isoformat()

            data.append(
                (
                    text_hash,
                    review.get("bank", ""),
                    review.get("rating"),
                    review.get("date", ""),
                    review.get("title", ""),
                    review["text"],
                    scraped_at,
                )
            )

        if not data:
            return 0

        # Batch insert with executemany
        self._begin_transaction()
        try:
            self.conn.executemany(
                """
                INSERT OR IGNORE INTO reviews (hash, bank, rating, date, title, text, scraped_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                data,
            )
            self._commit_transaction()
            return len(data)
        except sqlite3.Error as e:
            logger.error(f"Batch insert error: {e}")
            self._commit_transaction()
            return 0

    def get_stats(self) -> Dict:
        """
        Return database statistics.

        Returns:
            Dictionary with statistics
        """
        cursor = self.conn.execute("SELECT COUNT(*) FROM reviews")
        total = cursor.fetchone()[0]

        cursor = self.conn.execute("""
            SELECT bank, COUNT(*) as count
            FROM reviews
            GROUP BY bank
            ORDER BY count DESC
        """)
        by_bank = dict(cursor.fetchall())

        cursor = self.conn.execute("""
            SELECT rating, COUNT(*) as count
            FROM reviews
            GROUP BY rating
            ORDER BY rating
        """)
        by_rating = dict(cursor.fetchall())

        return {"total_reviews": total, "by_bank": by_bank, "by_rating": by_rating}

    def export_to_csv(self, output_path: str, bank: Optional[str] = None):
        """
        Export reviews to CSV.

        Args:
            output_path: Path to CSV file
            bank: Filter by bank (optional)
        """
        query = "SELECT bank, rating, date, title, text, scraped_at FROM reviews"
        params = []

        if bank:
            query += " WHERE bank = ?"
            params.append(bank)

        cursor = self.conn.execute(query, params)
        columns = ["bank", "rating", "date", "title", "text", "scraped_at"]

        df = pd.DataFrame(cursor.fetchall(), columns=columns)
        # Use robust quoting for quotes and newlines
        df.to_csv(
            output_path,
            index=False,
            encoding="utf-8",
            quoting=csv.QUOTE_ALL,
            quotechar='"',
            escapechar="\\",
        )
        logger.info(f"Exported {len(df)} reviews to {output_path}")

    def get_recent_reviews(self, bank: Optional[str] = None, limit: int = 100):
        """
        Return most recent reviews.

        Args:
            bank: Filter by bank (optional)
            limit: Maximum number of reviews

        Returns:
            List of tuples (bank, rating, date, text)
        """
        query = """
            SELECT bank, rating, date, text
            FROM reviews
        """
        params = []

        if bank:
            query += " WHERE bank = ?"
            params.append(bank)

        query += " ORDER BY scraped_at DESC LIMIT ?"
        params.append(limit)

        cursor = self.conn.execute(query, params)
        return cursor.fetchall()

    def _compute_hash(self, text: str) -> str:
        """
        Compute MD5 hash of text.

        Args:
            text: Review text

        Returns:
            MD5 hash truncated to 16 characters
        """
        return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]

    def close(self):
        """Close database connection with buffer flush."""
        # Flush buffer before closing
        if self._buffer:
            logger.info(f"Final buffer flush: {len(self._buffer)} reviews")
            self._flush_buffer()

        if self.conn:
            self.conn.close()
            logger.info("Database closed")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    with ReviewDatabase() as db:
        stats = db.get_stats()
        print(f"\n📊 Database Statistics:")
        print(f"   Total reviews: {stats['total_reviews']}")
        print(f"   By bank: {stats['by_bank']}")
        print(f"   By rating: {stats['by_rating']}")
