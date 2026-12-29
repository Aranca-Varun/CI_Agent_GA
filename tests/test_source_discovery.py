import unittest
from datetime import UTC, datetime, timedelta
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from pydantic import HttpUrl, TypeAdapter

from pythonproject.models import (
    CompetitorBucket,
    CompetitorProfile,
    DiscoveryConfig,
    SitemapSourceConfig,
)
from pythonproject.secure_ingestion import FetchedDocument
from pythonproject.sources import (
    _SecureDDGSHttpClient,
    _candidate,
    _canonical_url,
    _ddgs_candidates,
    _deduplicate_story_candidates,
    _google_news_candidates,
    _parse_feed,
    _parse_sitemap,
    discover_candidates,
)


class SourceDiscoveryTests(unittest.TestCase):
    def test_sitemap_index_and_news_sitemap_metadata(self):
        index_xml = b'''<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
            <sitemap><loc>https://example.com/news-sitemap.xml</loc></sitemap>
        </sitemapindex>'''
        news_xml = b'''<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"
            xmlns:news="http://www.google.com/schemas/sitemap-news/0.9">
            <url><loc>https://example.com/news/launch</loc><lastmod>2026-12-27T12:00:00Z</lastmod>
            <news:news><news:publication><news:name>Example</news:name><news:language>en</news:language></news:publication>
            <news:publication_date>2026-12-26T10:00:00Z</news:publication_date>
            <news:title>Example service launch</news:title></news:news></url>
        </urlset>'''
        now = datetime(2026, 12, 28, tzinfo=UTC)
        root, nested, index_candidates = _parse_sitemap(
            index_xml, "https://example.com/sitemap.xml", None,
            first_seen=True, cutoff=now, max_urls=50,
        )
        self.assertEqual(root, "sitemapindex")
        self.assertEqual(index_candidates, [])
        self.assertEqual(nested[0][0], "https://example.com/news-sitemap.xml")
        config = SitemapSourceConfig(
            url=TypeAdapter(HttpUrl).validate_python("https://example.com/news-sitemap.xml"),
            content_group="news",
        )
        _, _, candidates = _parse_sitemap(
            news_xml, "https://example.com/news-sitemap.xml", config,
            first_seen=False, cutoff=now.replace(day=1), max_urls=50,
        )
        self.assertEqual(candidates[0].title, "Example service launch")
        self.assertEqual(candidates[0].content_group, "news")
        self.assertEqual(candidates[0].published_at.date().isoformat(), "2026-12-26")

    def test_feed_parser_keeps_title_summary_date_and_external_id(self):
        rss = b'''<?xml version="1.0"?><rss version="2.0"><channel><item>
            <title>New consulting capability announced</title>
            <link>https://example.com/news/launch?utm_source=feed</link>
            <guid>urn:launch-1</guid><description>Summary text about the market expansion.</description>
            <pubDate>Sat, 26 Dec 2026 10:00:00 GMT</pubDate>
        </item></channel></rss>'''
        candidates = _parse_feed(rss, "https://example.com/feed.xml", True,
                                 datetime(2026, 12, 1, tzinfo=UTC))
        self.assertEqual(len(candidates), 1)
        self.assertEqual(str(candidates[0].url), "https://example.com/news/launch")
        self.assertEqual(candidates[0].external_id, "urn:launch-1")
        self.assertIn("market expansion", candidates[0].summary)
        self.assertTrue(candidates[0].historical_backfill)

    def test_cross_source_url_dedup_merges_provenance(self):
        company = CompetitorProfile(
            company_id="sample", name="Sample", competitor_bucket=CompetitorBucket.DIRECT,
            main_website=TypeAdapter(HttpUrl).validate_python("https://example.com/"),
            rss_feeds=[TypeAdapter(HttpUrl).validate_python("https://example.com/feed.xml")],
            updates_website=[TypeAdapter(HttpUrl).validate_python("https://example.com/news/")],
            discovery_config=DiscoveryConfig(discover_sitemaps_from_robots=False),
        )
        feed = b'''<rss version="2.0"><channel><item><title>Press release</title>
            <link>https://example.com/news/launch?utm_source=rss</link>
            <description>Official update summary</description></item></channel></rss>'''
        listing = b'<a href="/news/launch">Official service launch</a>'
        responses = {
            "https://example.com/feed.xml": FetchedDocument(
                "https://example.com/feed.xml", "https://example.com/feed.xml", "application/rss+xml", feed,
            ),
            "https://example.com/news/": FetchedDocument(
                "https://example.com/news/", "https://example.com/news/", "text/html", listing,
            ),
        }
        settings = SimpleNamespace(
            discovery=SimpleNamespace(historical_backfill_days=90, max_sitemap_depth=3,
                                      max_sitemap_documents=50, max_sitemap_urls=5000),
            fetch=SimpleNamespace(max_candidates_per_company=100),
            providers=SimpleNamespace(enable_google_news_rss=False),
        )
        with patch("pythonproject.sources.SETTINGS", settings), \
                patch("pythonproject.sources.fetch_document", side_effect=lambda url, **kwargs: responses[url]):
            candidates = discover_candidates(company, now=datetime(2026, 12, 28, tzinfo=UTC))
        self.assertEqual(len(candidates), 1)
        self.assertEqual(str(candidates[0].url), "https://example.com/news/launch")
        self.assertEqual(len(candidates[0].discovery_sources), 2)
        self.assertEqual(candidates[0].title, "Press release")

    def test_malformed_xml_is_rejected(self):
        with self.assertRaises(Exception):
            _parse_sitemap(
                b"<!DOCTYPE x [<!ENTITY e SYSTEM 'file:///etc/passwd'>]><urlset>&e;</urlset>",
                "https://example.com/sitemap.xml", None,
                first_seen=True, cutoff=datetime.now(UTC), max_urls=5,
            )

    def test_canonical_url_removes_tracking_query_but_keeps_functional_query(self):
        self.assertEqual(
            _canonical_url("https://example.com/story?id=12&utm_source=newsletter#section"),
            "https://example.com/story?id=12",
        )

    def test_story_dedup_keeps_primary_url_and_provider_provenance(self):
        published = datetime(2026, 12, 28, 12, tzinfo=UTC)
        official = _candidate(
            "https://company.example/news/launch", provider="company_feed",
            discovered_from="https://company.example/feed.xml",
            title="Company announces major expansion into new regional market",
            published_at=published, content_group="news",
        )
        search = _candidate(
            "https://publisher.example/business/company-expansion", provider="ddgs_news",
            discovered_from="https://duckduckgo.com/",
            title="Company announces major expansion into a new regional market",
            published_at=published + timedelta(hours=2), content_group="news",
        )
        results = _deduplicate_story_candidates([official, search])
        self.assertEqual(len(results), 1)
        self.assertEqual(str(results[0].url), "https://company.example/news/launch")
        self.assertIn("https://publisher.example/business/company-expansion",
                      {str(url) for url in results[0].alternate_urls})
        self.assertEqual(set(results[0].discovery_providers), {"company_feed", "ddgs_news"})

    def test_news_providers_run_concurrently_and_merge_in_stable_order(self):
        published = datetime(2026, 12, 28, 12, tzinfo=UTC)
        company = CompetitorProfile(
            company_id="sample", name="Sample", competitor_bucket=CompetitorBucket.DIRECT,
            discovery_config=DiscoveryConfig(discover_sitemaps_from_robots=False),
        )
        barrier = Barrier(3)

        def result(provider, url):
            barrier.wait(timeout=2)
            return [_candidate(
                url, provider=provider, discovered_from="https://provider.example/",
                title="Sample announces major expansion into new regional market",
                published_at=published, content_group="news",
            )]

        settings = SimpleNamespace(
            discovery=SimpleNamespace(historical_backfill_days=90, max_sitemap_depth=3,
                                      max_sitemap_documents=50, max_sitemap_urls=5000),
            fetch=SimpleNamespace(max_candidates_per_company=100),
            providers=SimpleNamespace(enable_google_news_rss=True, enable_ddgs_news=True,
                                      enable_ddgs_text=True, provider_concurrency=3),
        )
        with patch("pythonproject.sources.SETTINGS", settings), patch(
            "pythonproject.sources._google_news_candidates",
            side_effect=lambda *args: result("google_news_rss", "https://google.example/story"),
        ), patch(
            "pythonproject.sources._ddgs_candidates",
            side_effect=lambda provider, *args: result(provider, f"https://{provider}.example/story"),
        ):
            candidates = discover_candidates(company, now=published)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].provider, "google_news_rss")
        self.assertEqual(set(candidates[0].discovery_providers),
                         {"google_news_rss", "ddgs_news", "ddgs_text"})
        self.assertEqual(len(candidates[0].alternate_urls), 2)

    def test_robots_sitemap_inventory_is_compared_with_configured_sources(self):
        company = CompetitorProfile(
            company_id="sample", name="Sample", competitor_bucket=CompetitorBucket.DIRECT,
            main_website=TypeAdapter(HttpUrl).validate_python("https://example.com/"),
            discovery_config=DiscoveryConfig(),
        )
        robots = "https://example.com/robots.txt"
        sitemap = "https://example.com/news-sitemap.xml"
        responses = {
            robots: FetchedDocument(robots, robots, "text/plain", f"Sitemap: {sitemap}\n".encode()),
            sitemap: FetchedDocument(
                sitemap, sitemap, "application/xml",
                b'''<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
                    <url><loc>https://example.com/news/launch</loc></url></urlset>''',
            ),
        }
        settings = SimpleNamespace(
            discovery=SimpleNamespace(historical_backfill_days=90, max_sitemap_depth=3,
                                      max_sitemap_documents=50, max_sitemap_urls=5000),
            fetch=SimpleNamespace(max_candidates_per_company=100),
            providers=SimpleNamespace(enable_google_news_rss=False),
        )
        changes = []
        with patch("pythonproject.sources.SETTINGS", settings), \
                patch("pythonproject.sources.fetch_document", side_effect=lambda url, **kwargs: responses[url]):
            found = discover_candidates(company, on_source_inventory=changes.append,
                                         now=datetime(2026, 12, 28, tzinfo=UTC))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].content_group, "news")
        self.assertEqual(changes[0]["declared_but_not_configured"], [sitemap])

    def test_ddgs_results_are_normalized_and_non_https_links_rejected(self):
        records = [
            {"title": "Sample announces a major new market expansion", "url": "https://publisher.example/story",
             "body": "A summary", "date": "2026-12-27T12:00:00+00:00", "source": "Publisher"},
            {"title": "Ignore insecure result", "url": "http://publisher.example/story", "body": "", "date": ""},
        ]
        search = MagicMock()
        search.__enter__.return_value = search
        search.__exit__.return_value = False
        search.news.return_value = records
        engine = SimpleNamespace(http_client=None)
        search._get_engines.return_value = [engine]
        providers = SimpleNamespace(ddgs_timeout_seconds=8, ddgs_region="us-en",
                                    ddgs_safesearch="moderate", ddgs_timelimit="m",
                                    ddgs_max_results=10)
        with patch("pythonproject.sources.SETTINGS", SimpleNamespace(providers=providers)), \
                patch("ddgs.DDGS", return_value=search):
            candidates = _ddgs_candidates("ddgs_news", '"Sample"', datetime(2026, 12, 1, tzinfo=UTC))
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].provider, "ddgs_news")
        self.assertEqual(candidates[0].summary, "A summary")
        self.assertEqual(candidates[0].publisher, "Publisher")
        self.assertIsInstance(engine.http_client, _SecureDDGSHttpClient)
        search.news.assert_called_once()

    def test_ddgs_transport_uses_secure_fetcher_and_restricts_endpoints(self):
        response = FetchedDocument(
            "https://duckduckgo.com/news.js", "https://duckduckgo.com/news.js",
            "application/json", b'{"results": []}',
        )
        adapter = _SecureDDGSHttpClient()
        with patch("pythonproject.sources.fetch_document", return_value=response) as secure_fetch:
            result = adapter.request("GET", "https://duckduckgo.com/news.js", params={"q": "Sample Company"})
        self.assertEqual(result.status_code, 200)
        self.assertIn("q=Sample+Company", secure_fetch.call_args.args[0])
        secure_fetch.assert_called_once()
        with self.assertRaises(ValueError):
            adapter.request("POST", "https://duckduckgo.com/news.js", data={"q": "Sample"})
        with self.assertRaises(ValueError):
            adapter.request("GET", "https://evil.example/search", params={"q": "Sample"})

    def test_google_news_uses_competitor_region_locale(self):
        company = CompetitorProfile(
            company_id="sample",
            name="Sample",
            region="India",
            competitor_bucket=CompetitorBucket.DIRECT,
            main_website=TypeAdapter(HttpUrl).validate_python("https://example.com/"),
        )
        feed = b'''<rss version="2.0"><channel><item>
            <title>Sample announces India expansion</title>
            <link>https://example.com/story</link>
            <pubDate>Sat, 26 Dec 2026 10:00:00 GMT</pubDate>
        </item></channel></rss>'''
        document = FetchedDocument(
            "https://news.google.com/rss/search", "https://news.google.com/rss/search",
            "application/rss+xml", feed,
        )
        with patch("pythonproject.sources.fetch_document", return_value=document) as secure_fetch:
            candidates = _google_news_candidates(
                company, '"Sample"', datetime(2026, 12, 1, tzinfo=UTC),
            )
        self.assertEqual(len(candidates), 1)
        requested_url = secure_fetch.call_args.args[0]
        self.assertIn("hl=en-IN", requested_url)
        self.assertIn("gl=IN", requested_url)
        self.assertIn("ceid=IN%3Aen", requested_url)


if __name__ == "__main__":
    unittest.main()
