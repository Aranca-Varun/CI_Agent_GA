import tempfile
import unittest
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import HttpUrl, TypeAdapter

from pythonproject.database import Database
from pythonproject.models import (
    ArticleCategory,
    ArticleMetadata,
    ArticleRecord,
    CompetitorBucket,
    ReviewStatus,
)


class DatabasePersistenceTests(unittest.TestCase):
    def test_discovery_source_and_candidate_state_survive_profile_upserts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Database(Path(temporary_directory) / "state.db")
            database.initialize()
            database.upsert_company("sample", "Sample", "competitor", {"enabled": True}, [])
            database.save_discovery_source_state("sample", "https://example.com/feed.xml", {
                "etag": 'W/"feed-v1"',
                "last_modified": "Sun, 27 Dec 2026 10:00:00 GMT",
                "checked_at": "2026-12-28T10:00:00+00:00",
                "candidate_records": [{"url": "https://example.com/news/1", "provider": "rss"}],
            })
            database.save_candidate_state("sample", "https://example.com/news/1", {
                "metadata_fingerprint": "fingerprint-1",
                "processed_at": "2026-12-28T10:00:00+00:00",
            })

            database.upsert_company("sample", "Sample", "competitor", {"enabled": True}, [])

            source_state = database.get_discovery_source_state("sample", "https://example.com/feed.xml")
            candidate_state = database.get_candidate_state("sample", "https://example.com/news/1")
            self.assertEqual(source_state["etag"], 'W/"feed-v1"')
            self.assertEqual(source_state["candidate_records"][0]["provider"], "rss")
            self.assertEqual(candidate_state["metadata_fingerprint"], "fingerprint-1")

    def test_article_vector_source_run_and_logs_are_persisted(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = Database(Path(temporary_directory) / "test.db")
            database.initialize()
            run_id = database.start_fetch_run("Example Competitor", "test")
            article = ArticleRecord(
                article_id="article-1",
                title="New consulting capability",
                normalized_text="The company announced a new consulting capability.",
                metadata=ArticleMetadata(
                    company_name="Example Competitor",
                    region="Global",
                    competitor_bucket=CompetitorBucket.DIRECT,
                    segment="Growth strategy",
                    article_category=ArticleCategory.SERVICE_CAPABILITY,
                    impact_score=7,
                    impact_label="High",
                    source_urls=[TypeAdapter(HttpUrl).validate_python("https://example.com/news/1")],
                    source_date=datetime.now(UTC),
                    review_status=ReviewStatus.PENDING,
                    confidence=0.88,
                ),
            )
            database.insert_article(
                article,
                "content-hash-1",
                0.88,
                "test_provider",
                "https://example.com/news/1",
                np.ones(384, dtype=np.float32),
                384,
                "test-model",
                "article:example",
            )
            database.log_event(run_id, "INFO", "article_stored", "Stored test article", {"article_id": "article-1"})
            with closing(database.connect()) as connection:
                connection.execute(
                    "INSERT INTO review_items(article_id, reason) VALUES (?, ?)",
                    ("article-1", "test review"),
                )
                connection.commit()
            database.resolve_review("article-1", "approved", "test-reviewer", "verified")
            database.finish_fetch_run(run_id, {"fetched": 1, "stored": 1})

            with closing(database.connect()) as connection:
                article_row = connection.execute(
                    "SELECT article_id, review_status FROM articles WHERE article_id = ?",
                    ("article-1",),
                ).fetchone()
                source_count = connection.execute(
                    "SELECT COUNT(*) FROM article_sources WHERE article_id = ?", ("article-1",)
                ).fetchone()[0]
                vector_count = connection.execute(
                    "SELECT COUNT(*) FROM vector_embeddings WHERE subject_id = ?", ("article-1",)
                ).fetchone()[0]
                run_row = connection.execute(
                    "SELECT fetched_count, stored_count, status FROM fetch_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                log_count = connection.execute(
                    "SELECT COUNT(*) FROM fetch_logs WHERE run_id = ?", (run_id,)
                ).fetchone()[0]
                review_row = connection.execute(
                    "SELECT status, reviewer, reviewer_notes FROM review_items WHERE article_id = ?",
                    ("article-1",),
                ).fetchone()

            self.assertEqual(article_row["review_status"], "approved")
            self.assertEqual(source_count, 1)
            self.assertEqual(vector_count, 1)
            self.assertEqual(run_row["fetched_count"], 1)
            self.assertEqual(run_row["stored_count"], 1)
            self.assertEqual(run_row["status"], "completed")
            self.assertEqual(log_count, 1)
            self.assertEqual(review_row["status"], "approved")
            self.assertEqual(review_row["reviewer"], "test-reviewer")
            self.assertEqual(review_row["reviewer_notes"], "verified")


if __name__ == "__main__":
    unittest.main()



