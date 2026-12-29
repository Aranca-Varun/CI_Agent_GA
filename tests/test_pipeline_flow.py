import json
import logging
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pydantic import HttpUrl, TypeAdapter

from pythonproject.database import Database
from pythonproject.models import (
    ArticleCandidate,
    ArticleTextBlock,
    CompetitorBucket,
    CompetitorProfile,
    CompetitorRegistry,
    DiscoveryConfig,
)
from pythonproject.pipeline import _article_text_similarity, _store_candidate
from pythonproject.secure_ingestion import FetchSecurityError, FetchedDocument
from pythonproject.sources import discover_candidates
from pythonproject.vector_store import SQLiteVectorStore


class StubEmbedder:
    def encode_one(self, text: str) -> np.ndarray:
        return np.ones(384, dtype=np.float32)


class PipelineFlowTests(unittest.TestCase):
    def test_selected_registry_competitors_have_null_updates_pages(self):
        registry_path = Path(__file__).parents[1] / "seed_data" / "competitors.json"
        registry_data = json.loads(registry_path.read_text(encoding="utf-8"))
        expected = {"Benori", "IMARC Group", "1Lattice", "Zinnov", "Infiniti Research", "Ken Research"}
        selected = {
            item["company_id"]: item for item in registry_data["competitors"]
            if item["company_id"] in expected
        }
        self.assertEqual(set(selected), expected)
        self.assertTrue(all(item["updates_website"] is None for item in selected.values()))
        normalized = CompetitorRegistry.model_validate(registry_data)
        companies = {item.company_id: item for item in normalized.competitors}
        self.assertTrue(all(not companies[key].updates_website for key in expected))

    def test_updates_pages_are_optional_and_only_configured_pages_are_parsed(self):
        company = CompetitorProfile(
            company_id="example-competitor", name="Example Competitor",
            competitor_bucket=CompetitorBucket.DIRECT,
            main_website="https://example.com/",
            updates_website=["https://example.com/news/", "https://example.com/insights/"],
            discovery_config=DiscoveryConfig(discover_sitemaps_from_robots=False),
        )
        pages = {
            "https://example.com/news/": b'<a href="/news/launch">Launch</a><a href="/careers">Jobs</a>',
            "https://example.com/insights/": b'<a href="/insights/report">Report</a><a href="https://other.example/news/story">External</a>',
        }

        def fetch_page(url):
            return FetchedDocument(url, url, "text/html", pages[url])

        with patch("pythonproject.sources.SETTINGS", SimpleNamespace(
            providers=SimpleNamespace(enable_google_news_rss=False),
        )), patch("pythonproject.sources.fetch_document", side_effect=fetch_page) as fetch:
            candidates = discover_candidates(company)
        self.assertEqual([str(item.url) for item in candidates], [
            "https://example.com/news/launch", "https://example.com/insights/report",
        ])
        self.assertEqual(fetch.call_count, 2)
        self.assertNotIn("https://example.com/", [call.args[0] for call in fetch.call_args_list])

    def test_missing_or_blank_updates_page_skips_website_link_discovery(self):
        for updates_website in (None, ""):
            with self.subTest(updates_website=updates_website):
                company = CompetitorProfile(
                    company_id="example-competitor", name="Example Competitor",
                    competitor_bucket=CompetitorBucket.DIRECT,
                    main_website="https://example.com/", updates_website=updates_website,
                    discovery_config=DiscoveryConfig(discover_sitemaps_from_robots=False),
                )
                with patch("pythonproject.sources.SETTINGS", SimpleNamespace(
                    providers=SimpleNamespace(enable_google_news_rss=False),
                )), patch("pythonproject.sources.fetch_document") as fetch:
                    self.assertEqual(discover_candidates(company), [])
                fetch.assert_not_called()

    def test_candidate_is_stored_once_and_duplicate_url_is_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "pipeline.db"
            database = Database(db_path)
            database.initialize()
            vector_store = SQLiteVectorStore(db_path, 384, "test-model")
            vector_store.upsert("seed_offering", "0:Growth Strategy", np.ones(384, dtype=np.float32))
            run_id = database.start_fetch_run("Example Competitor", "test")
            company = CompetitorProfile(
                company_id="example-competitor", name="Example Competitor", region="Global",
                competitor_bucket=CompetitorBucket.DIRECT,
                main_website=TypeAdapter(HttpUrl).validate_python("https://example.com"),
                enabled=True,
            )
            candidates = [
                ArticleCandidate(url="https://example.com/news/1", provider="test", title="New service launch"),
                ArticleCandidate(url="https://example.com/news/2", provider="test", title="New service launch"),
            ]
            content = "The company launches a new consulting service and expands its market offering."
            document = FetchedDocument("https://example.com/news/1", "https://example.com/news/1", "text/plain", content.encode())
            blocks = [ArticleTextBlock(text=content, source_kind="web_document", element_type="p")]
            counts = {"fetched": 0, "discarded": 0, "duplicates": 0, "review": 0, "stored": 0}
            with patch("pythonproject.pipeline.fetch_document", return_value=document), \
                    patch("pythonproject.pipeline.extract_untrusted_text", return_value=blocks):
                for candidate in candidates:
                    _store_candidate(candidate, company, run_id, database, vector_store,
                                     StubEmbedder(), logging.getLogger("pipeline-test"), counts)
            with closing(database.connect()) as connection:
                article_count = connection.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
                source_count = connection.execute("SELECT COUNT(*) FROM article_sources").fetchone()[0]
                embedding_count = connection.execute(
                    "SELECT COUNT(*) FROM vector_embeddings WHERE subject_type = ?",
                    ("article:example-competitor",),
                ).fetchone()[0]
            self.assertEqual(counts["stored"], 1)
            self.assertEqual(counts["duplicates"], 1)
            self.assertEqual(article_count, 1)
            self.assertEqual(source_count, 2)
            self.assertEqual(embedding_count, 1)

    def test_candidate_tries_one_alternate_after_primary_fetch_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "pipeline.db"
            database = Database(db_path)
            database.initialize()
            vector_store = SQLiteVectorStore(db_path, 384, "test-model")
            vector_store.upsert("seed_offering", "0:Growth Strategy", np.ones(384, dtype=np.float32))
            run_id = database.start_fetch_run("Example Competitor", "test")
            company = CompetitorProfile(
                company_id="example-competitor", name="Example Competitor",
                competitor_bucket=CompetitorBucket.DIRECT,
            )
            candidate = ArticleCandidate(
                url="https://primary.example/news/launch", provider="company_feed",
                title="New consulting service expansion",
                alternate_urls=["https://publisher.example/news/launch"],
                discovery_providers=["company_feed", "google_news_rss"],
            )
            content = "The company launches a new consulting service and expands its market offering."
            alternate = FetchedDocument(
                "https://publisher.example/news/launch", "https://publisher.example/news/launch",
                "text/plain", content.encode(),
            )
            blocks = [ArticleTextBlock(text=content, source_kind="web_document", element_type="p")]
            counts = {"fetched": 0, "discarded": 0, "duplicates": 0, "review": 0, "stored": 0}

            def fetch(url):
                if url == "https://primary.example/news/launch":
                    raise FetchSecurityError("primary blocked by robots")
                return alternate

            with patch("pythonproject.pipeline.fetch_document", side_effect=fetch) as fetch_mock, \
                    patch("pythonproject.pipeline.extract_untrusted_text", return_value=blocks):
                processed = _store_candidate(
                    candidate, company, run_id, database, vector_store, StubEmbedder(),
                    logging.getLogger("pipeline-fallback-test"), counts,
                )
            self.assertTrue(processed)
            self.assertEqual(fetch_mock.call_count, 2)
            self.assertEqual(fetch_mock.call_args_list[-1].args[0], "https://publisher.example/news/launch")
            self.assertEqual(counts["stored"], 1)

    def test_full_text_shingle_similarity_rejects_syndicated_copies(self):
        left = " ".join(["the", "company", "announced", "a", "major", "expansion"] * 250)
        right = " ".join(["the", "company", "announced", "a", "major", "expansion"] * 249 + ["today"])
        unrelated = " ".join([f"differentword{i}" for i in range(1500)])
        self.assertGreaterEqual(_article_text_similarity(left, right), 0.85)
        self.assertLess(_article_text_similarity(left, unrelated), 0.10)


if __name__ == "__main__":
    unittest.main()