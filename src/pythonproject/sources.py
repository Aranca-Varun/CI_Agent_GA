import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from types import SimpleNamespace
from typing import Callable
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import feedparser
from bs4 import BeautifulSoup
from defusedxml import ElementTree as SafeElementTree
from pydantic import HttpUrl, TypeAdapter

from .config import SETTINGS
from .database import Database
from .logging_utils import safe_source_url
from .models import (
    ArticleCandidate,
    CompetitorProfile,
    ContentGroup,
    ProcessingMode,
    SitemapSourceConfig,
)
from .secure_ingestion import FetchedDocument, fetch_document

_HTTP_URL = TypeAdapter(HttpUrl)


def _to_datetime(value) -> datetime | None:
    if not value:
        return None
    try:
        return datetime(*value[:6], tzinfo=UTC)
    except (TypeError, ValueError):
        return None


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _canonical_url(url: str) -> str:
    parsed = urlsplit(url.strip())
    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.casefold().startswith("utm_") and key.casefold() not in {
            "gclid",
            "fbclid",
        }
    ]
    path = parsed.path or "/"
    return urlunsplit((
        parsed.scheme.casefold(), parsed.netloc.casefold(), path,
        urlencode(query, doseq=True), "",
    ))


def _content_group(*values: str) -> ContentGroup:
    value = " ".join(values).casefold().replace("-", "_")
    if any(token in value for token in ("press_release", "pressrelease", "press/")):
        return "press_releases"
    if any(
            token in value for token in
            ("in_the_press", "media_coverage", "media/", "newsroom")
    ):
        return "media_coverage"
    if "news" in value:
        return "news"
    if any(token in value for token in ("leadership", "management_team", "executive")):
        return "leadership"
    if any(token in value for token in ("white_paper", "whitepaper", "white_papers")):
        return "whitepapers"
    if any(token in value for token in ("case_stud", "casestud")):
        return "case_studies"
    if any(token in value for token in ("report", "research_report")):
        return "reports"
    if any(token in value for token in ("event", "webinar")):
        return "events"
    if any(token in value for token in ("blog", "post-sitemap")):
        return "blogs"
    if any(token in value for token in ("insight", "perspective", "digest")):
        return "insights"
    return "other"


def _processing_mode(group: ContentGroup) -> ProcessingMode:
    if group in {"news", "press_releases", "media_coverage"}:
        return "article_discovery"
    if group == "leadership":
        return "profile_change_monitoring"
    return "article_discovery_prefilter"


def _local_name(element) -> str:
    return element.tag.rsplit("}", 1)[-1].casefold()


def _child_text(element, target_name: str) -> str | None:
    for child in element.iter():
        if _local_name(child) == target_name.casefold() and child.text:
            return " ".join(child.text.split())
    return None


def _candidate(
    url: str,
    *,
    provider: str,
    discovered_from: str,
    title: str = "",
    summary: str = "",
    publisher: str | None = None,
    published_at: datetime | None = None,
    updated_at: datetime | None = None,
    external_id: str | None = None,
    content_group: ContentGroup = "other",
    processing_mode: ProcessingMode | None = None,
    needs_review: bool = True,
    historical_backfill: bool = False,
) -> ArticleCandidate:
    normalized_url = safe_source_url(_canonical_url(url))
    safe_discovered_from = safe_source_url(discovered_from)
    return ArticleCandidate(
        url=_HTTP_URL.validate_python(normalized_url),
        provider=provider,
        title=title[:1000],
        summary=summary[:4000],
        publisher=publisher[:300] if publisher else None,
        published_at=published_at,
        updated_at=updated_at,
        external_id=external_id,
        discovered_from=_HTTP_URL.validate_python(safe_discovered_from),
        discovery_sources=[_HTTP_URL.validate_python(safe_discovered_from)],
        discovery_providers=[provider],
        content_group=content_group,
        processing_mode=processing_mode or _processing_mode(content_group),
        needs_review=needs_review,
        historical_backfill=historical_backfill,
    )


def _merge_candidate(
    candidates: dict[str, ArticleCandidate],
    candidate: ArticleCandidate,
) -> None:
    key = str(candidate.url)
    previous = candidates.get(key)
    if previous is None:
        candidates[key] = candidate
        return
    _merge_candidate_data(previous, candidate)


def _merge_candidate_data(
    previous: ArticleCandidate,
    candidate: ArticleCandidate,
) -> None:
    sources = {str(source): source for source in previous.discovery_sources}
    if candidate.discovered_from:
        sources[str(candidate.discovered_from)] = candidate.discovered_from
    previous.discovery_sources = list(sources.values())
    providers = set(previous.discovery_providers or [previous.provider])
    providers.update(candidate.discovery_providers or [candidate.provider])
    previous.discovery_providers = sorted(providers)
    existing_alternates = {str(item) for item in previous.alternate_urls}
    url_to_add = candidate.url if str(candidate.url) != str(previous.url) else None
    if (url_to_add and str(url_to_add) not in existing_alternates
            and len(previous.alternate_urls) < 5):
        previous.alternate_urls.append(url_to_add)
        existing_alternates.add(str(url_to_add))
    for alternate_url in candidate.alternate_urls:
        if (str(alternate_url) != str(previous.url) and str(
                alternate_url,
        ) not in existing_alternates
                and len(previous.alternate_urls) < 5):
            previous.alternate_urls.append(alternate_url)
            existing_alternates.add(str(alternate_url))
    if not previous.title and candidate.title:
        previous.title = candidate.title
    if not previous.summary and candidate.summary:
        previous.summary = candidate.summary
    if not previous.publisher and candidate.publisher:
        previous.publisher = candidate.publisher
    if previous.published_at is None:
        previous.published_at = candidate.published_at
    if previous.updated_at is None:
        previous.updated_at = candidate.updated_at
    previous.needs_review = previous.needs_review or candidate.needs_review
    previous.historical_backfill = (
        previous.historical_backfill or candidate.historical_backfill
    )


def _normalized_title(title: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", title.casefold()))


def _same_story(left: ArticleCandidate, right: ArticleCandidate) -> bool:
    """Conservatively match near-identical headlines before paying for article
    fetches."""
    left_title = _normalized_title(left.title)
    right_title = _normalized_title(right.title)
    if len(left_title.split()) < 4 or len(right_title.split()) < 4:
        return False
    if left.published_at and right.published_at:
        if abs((left.published_at - right.published_at).total_seconds()) > 72 * 60 * 60:
            return False
    elif left_title != right_title:
        return False
    if left_title == right_title:
        return True
    left_words, right_words = set(left_title.split()), set(right_title.split())
    overlap = len(left_words & right_words) / max(1, len(left_words | right_words))
    return overlap >= 0.88 and SequenceMatcher(
        None,
        left_title,
        right_title,
    ).ratio() >= 0.94


def _deduplicate_story_candidates(candidates: list[ArticleCandidate]) -> list[
    ArticleCandidate
]:
    deduplicated: list[ArticleCandidate] = []
    for candidate in candidates:
        duplicate = next(
            (existing for existing in deduplicated
                if str(existing.url) == str(candidate.url) or _same_story(
                existing,
                candidate,
            )),
            None,
        )
        if duplicate is None:
            deduplicated.append(candidate)
        else:
            _merge_candidate_data(duplicate, candidate)
    return deduplicated


def _search_query_for_company(company: CompetitorProfile) -> str:
    terms = company.relevant_segments[:4]
    if not terms:
        terms = [offering.segment for offering in company.offerings[:4]]
    segment_query = " OR ".join(f'"{term}"' for term in terms)
    return f'"{company.name}" ({segment_query})' if segment_query else f'"{company.name}"'


class _SecureDDGSHttpClient:
    """Adapt DDGS GET requests to the project's DNS-pinned, robots-aware fetcher."""

    def __init__(self, headers: dict[str, str] | None = None) -> None:
        self.client = self
        self.headers: dict[str, str] = dict(headers or {})

    def headers_update(self, headers: dict[str, str]) -> None:
        self.headers.update(headers)

    def request(
        self,
        method: str,
        url: str,
        *,
        params=None,
        data=None,
        headers=None,
        **_kwargs,
    ):
        if method.upper() != "GET" or data:
            raise ValueError("Only GET-based DDGS search requests are permitted")
        parsed_url = urlsplit(url)
        if parsed_url.scheme.lower() != "https" or parsed_url.hostname not in {
            "duckduckgo.com", "html.duckduckgo.com",
        }:
            raise ValueError(
                "DDGS transport is restricted to DuckDuckGo HTTPS endpoints",
            )
        if params:
            query = urlencode(params, doseq=True)
            separator = "&" if urlsplit(url).query else "?"
            url = f"{url}{separator}{query}"
        request_headers = {
            **self.headers, **(headers or {}),
            "Accept-Encoding": "identity",
        }
        document: FetchedDocument = fetch_document(url, headers=request_headers)
        return SimpleNamespace(
            status_code=document.status_code,
            content=document.content,
            text=document.content.decode("utf-8", errors="replace"),
        )


def _google_news_candidates(
    company: CompetitorProfile,
    query: str,
    cutoff: datetime,
) -> list[ArticleCandidate]:
    hl, gl, ceid = _REGION_LOCALE.get(
        company.region,
        ("en-US", "US", "US:en"),
    )
    params = urlencode({"q": query, "hl": hl, "gl": gl, "ceid": ceid})
    feed_url = f"https://news.google.com/rss/search?{params}"
    document = fetch_document(feed_url)
    parsed_feed = feedparser.parse(document.content)
    if parsed_feed.bozo:
        raise ValueError("Google News returned an invalid RSS feed")
    if not parsed_feed.entries and query != f'"{company.name}"':
        query = f'"{company.name}"'
        params = urlencode({"q": query, "hl": hl, "gl": gl, "ceid": ceid})
        feed_url = f"https://news.google.com/rss/search?{params}"
        document = fetch_document(feed_url)
        parsed_feed = feedparser.parse(document.content)
        if parsed_feed.bozo:
            raise ValueError("Google News returned an invalid fallback RSS feed")
    results = []
    for entry in parsed_feed.entries:
        published = _to_datetime(
            entry.get("published_parsed") or entry.get("updated_parsed"),
        )
        if published and published < cutoff:
            continue
        link = entry.get("link")
        if not link:
            continue
        results.append(
            _candidate(
                link, provider="google_news_rss", discovered_from=feed_url,
                title=entry.get("title", ""), summary=entry.get("summary", ""),
                published_at=published, content_group="news", needs_review=True,
            ),
        )
    return results


def _ddgs_candidates(
    provider: str,
    query: str,
    cutoff: datetime,
    region: str = "",
) -> list[ArticleCandidate]:
    import ddgs
    from ddgs import DDGS

    if getattr(ddgs, "__version__", "") != _SUPPORTED_DDGS_VERSION:
        raise RuntimeError(
            f"DDGS {_SUPPORTED_DDGS_VERSION} is required for the secure engine adapter; "
            f"installed version is {getattr(ddgs, '__version__', 'unknown')}"
        )

    settings = SETTINGS.providers
    ddgs_region = _DDGS_REGION.get(region, settings.ddgs_region)
    with DDGS(timeout=settings.ddgs_timeout_seconds, verify=True) as search:
        category = "news" if provider == "ddgs_news" else "text"
        engines = search._get_engines(category, "duckduckgo")
        for engine in engines:
            old_client = getattr(engine.http_client, "client", None)
            close = getattr(old_client, "close", None)
            if callable(close):
                close()
            engine.http_client = _SecureDDGSHttpClient(
                dict(getattr(engine, "headers_update", {})),
            )
        if provider == "ddgs_news":
            records = search.news(
                query, region=ddgs_region, safesearch=settings.ddgs_safesearch,
                timelimit=settings.ddgs_timelimit if settings.ddgs_timelimit in {
                    "d", "w", "m",
                } else "m",
                max_results=settings.ddgs_max_results,
                backend="duckduckgo",
            )
        else:
            records = search.text(
                query,
                region=ddgs_region,
                safesearch=settings.ddgs_safesearch,
                timelimit=settings.ddgs_timelimit,
                max_results=settings.ddgs_max_results,
                backend="duckduckgo",
            )
    results = []
    for record in records:
        link = record.get("url") or record.get("href")
        if not isinstance(link, str) or urlsplit(link).scheme.lower() != "https":
            continue
        published = _parse_datetime(record.get("date"))
        if published and published < cutoff:
            continue
        title = str(record.get("title", "")).strip()
        if not title:
            continue
        summary = str(record.get("body", ""))
        results.append(
            _candidate(
                link,
                provider=provider,
                discovered_from="https://duckduckgo.com/",
                title=title,
                summary=summary,
                publisher=str(record.get("source", "")).strip() or None,
                published_at=published,
                content_group="news" if provider == "ddgs_news" else _content_group(
                    link, title, summary,
                ),
                needs_review=True,
            ),
        )
    return results


def _hydrate_candidates(records) -> list[ArticleCandidate]:
    candidates = []
    for record in records if isinstance(records, list) else []:
        try:
            candidates.append(ArticleCandidate.model_validate(record))
        except Exception:
            continue
    return candidates


def _fetch_with_source_state(
    url: str, database: Database | None,
    company: CompetitorProfile,
):
    source_state = (
        database.get_discovery_source_state(company.company_id, url) if database else {}
    )
    headers = {}
    if source_state.get("etag"):
        headers["If-None-Match"] = source_state["etag"]
    if source_state.get("last_modified"):
        headers["If-Modified-Since"] = source_state["last_modified"]
    document = fetch_document(url, headers=headers) if headers else fetch_document(url)
    return document, source_state


def _save_source_state(
    database: Database | None, company: CompetitorProfile,
    url: str, document, **values,
) -> None:
    if database is None:
        return
    headers = {key.casefold(): value for key, value in
        document.response_headers.items()}
    database.save_discovery_source_state(
        company.company_id,
        url,
        {
            "etag": headers.get("etag"),
            "last_modified": headers.get("last-modified"),
            "checked_at": datetime.now(UTC).isoformat(),
            **values,
        },
    )


def _in_backfill_window(candidate: ArticleCandidate, cutoff: datetime) -> bool:
    candidate_date = candidate.published_at or candidate.updated_at
    if candidate_date is None:
        return True
    if candidate_date.tzinfo is None:
        candidate_date = candidate_date.replace(tzinfo=UTC)
    return candidate_date >= cutoff


def _normalize_candidate_age(
    candidate: ArticleCandidate, *, first_seen: bool,
    cutoff: datetime,
) -> bool:
    if not _in_backfill_window(candidate, cutoff):
        return False
    if first_seen and (candidate.published_at or candidate.updated_at):
        candidate.historical_backfill = True
        candidate.needs_review = True
    return True


def _parse_sitemap(
    content: bytes, source_url: str, source_config: SitemapSourceConfig | None,
    first_seen: bool, cutoff: datetime, max_urls: int,
):
    root = SafeElementTree.fromstring(content)
    root_name = _local_name(root)
    nested = []
    candidates = []
    group_hint = source_config.content_group if source_config else "other"
    mode_hint = source_config.processing_mode if source_config else None
    needs_review = source_config.needs_review if source_config else True
    for item in list(root)[:max_urls]:
        if root_name == "sitemapindex" and _local_name(item) == "sitemap":
            loc = _child_text(item, "loc")
            if loc:
                nested.append((loc, group_hint, mode_hint, needs_review))
            continue
        if root_name != "urlset" or _local_name(item) != "url":
            continue
        loc = _child_text(item, "loc")
        if not loc:
            continue
        lastmod = _parse_datetime(_child_text(item, "lastmod"))
        news_title = (
            _child_text(item, "title") if any(
                _local_name(part) == "news" for part in item.iter()
            ) else None
        )
        news_date = None
        for part in item.iter():
            if _local_name(part) == "publication_date" and part.text:
                news_date = _parse_datetime(part.text.strip())
                break
        inferred_group = group_hint if group_hint != "other" else _content_group(
            source_url,
            loc,
            news_title or "",
        )
        candidate = _candidate(
            loc,
            provider="sitemap",
            discovered_from=source_url,
            title=news_title or "",
            published_at=news_date or lastmod,
            updated_at=lastmod,
            content_group=inferred_group,
            processing_mode=mode_hint or _processing_mode(inferred_group),
            needs_review=needs_review or inferred_group in {
                "reports",
                "case_studies",
                "whitepapers",
                "other",
            },
            historical_backfill=first_seen and bool(news_date or lastmod),
        )
        if _normalize_candidate_age(candidate, first_seen=first_seen, cutoff=cutoff):
            candidates.append(candidate)
    return root_name, nested, candidates


def _parse_feed(
    content: bytes, feed_url: str, first_seen: bool,
    cutoff: datetime, content_group: ContentGroup | None = None,
    needs_review: bool = True,
) -> list[ArticleCandidate]:
    parsed = feedparser.parse(content)
    if parsed.bozo and not parsed.entries:
        raise ValueError("Malformed or empty RSS/Atom feed")
    candidates = []
    for entry in parsed.entries:
        link = entry.get("link")
        if not link:
            continue
        published = _to_datetime(
            entry.get("published_parsed") or entry.get("updated_parsed"),
        )
        updated = _to_datetime(entry.get("updated_parsed"))
        group = content_group or _content_group(
            feed_url,
            entry.get("title", ""),
            entry.get("tags", [{}])[0].get("term", "") if entry.get("tags") else "",
        )
        candidate = _candidate(
            link,
            provider="atom" if getattr(parsed, "version", "").casefold().startswith(
                "atom",
            ) else "rss",
            discovered_from=feed_url,
            title=entry.get("title", ""),
            summary=entry.get("summary", "") or entry.get("description", ""),
            published_at=published,
            updated_at=updated,
            external_id=entry.get("id") or entry.get("guid"),
            content_group=group,
            needs_review=needs_review or group in {
                "reports",
                "case_studies",
                "whitepapers",
                "other",
            },
            historical_backfill=first_seen and bool(published or updated),
        )
        if _normalize_candidate_age(candidate, first_seen=first_seen, cutoff=cutoff):
            candidates.append(candidate)
    return candidates


def _parse_html_listing(document, page_url: str) -> list[ArticleCandidate]:
    soup = BeautifulSoup(document.content, "html.parser")
    source_host = (urlsplit(document.final_url).hostname or "").casefold()
    result = []
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href", "")).strip()
        if not href or href.startswith(("#", "mailto:", "javascript:", "data:")):
            continue
        absolute_url = urljoin(document.final_url, href)
        parsed = urlsplit(absolute_url)
        path = parsed.path.casefold()
        if (
                not parsed.hostname
                or parsed.hostname.casefold() != source_host
                or parsed.scheme != "https"
                or not any(
            token in path for token in
            ("news", "insight", "blog", "press", "article", "media")
        )
        ):
            continue
        title = " ".join(anchor.get_text(" ").split())
        container = anchor.find_parent(["article", "li"])
        if container is None:
            container = anchor.parent
        summary = " ".join(container.get_text(" ").split()) if container else ""
        time_tag = container.find("time") if container else None
        time_value = None
        if time_tag:
            time_value = time_tag.get("datetime") or time_tag.get_text(strip=True)
        published = _parse_datetime(str(time_value) if time_value is not None else None)
        group = _content_group(path, title, page_url)
        result.append(
            _candidate(
                absolute_url,
                provider="company_updates_page",
                discovered_from=page_url,
                title=title,
                summary=summary,
                published_at=published,
                content_group=group,
                needs_review=True,
            ),
        )
    return result


def discover_candidates(
    company: CompetitorProfile,
    max_candidates: int = 100,
    on_error: Callable[[str, str, Exception], None] | None = None,
    on_source_inventory: Callable[[dict[str, object]], None] | None = None,
    database: Database | None = None,
    now: datetime | None = None,
) -> list[ArticleCandidate]:
    """Discover company and search-provider candidates with deterministic merging."""
    now = now or datetime.now(UTC)
    discovery_settings = getattr(SETTINGS, "discovery", None)
    fetch_settings = getattr(SETTINGS, "fetch", None)
    max_sitemap_depth = getattr(discovery_settings, "max_sitemap_depth", 3)
    max_sitemap_documents = getattr(discovery_settings, "max_sitemap_documents", 50)
    max_sitemap_urls = getattr(discovery_settings, "max_sitemap_urls", 5000)
    backfill_days = getattr(discovery_settings, "historical_backfill_days", 90)
    max_candidates = min(max_candidates, getattr(fetch_settings, "max_candidates_per_company", max_candidates))
    cutoff = now - timedelta(days=backfill_days)

    candidates: dict[str, ArticleCandidate] = {}
    visited_sources: set[str] = set()
    sitemap_documents = 0
    sitemap_entries = 0

    def report_error(provider: str, source_url: str, error: Exception) -> None:
        if on_error:
            on_error(provider, source_url, error)

    def cached_candidates(state: dict) -> list[ArticleCandidate]:
        return [
            item for item in _hydrate_candidates(state.get("candidate_records", []))
            if _in_backfill_window(item, cutoff)
        ]

    def fetch_source(url: str, provider: str, parser, *,
                     config: SitemapSourceConfig | None = None, depth: int = 0) -> None:
        nonlocal sitemap_documents, sitemap_entries
        normalized = _canonical_url(url)
        if normalized in visited_sources or len(candidates) >= max_candidates:
            return
        if provider == "sitemap":
            if sitemap_documents >= max_sitemap_documents:
                return
            sitemap_documents += 1
        visited_sources.add(normalized)
        try:
            document, state = _fetch_with_source_state(normalized, database, company)
            if document.status_code == 304:
                discovered = cached_candidates(state)
                nested = state.get("nested_sitemaps", [])
            else:
                discovered, nested = parser(document, state, config)
                _save_source_state(
                    database, company, normalized, document,
                    candidate_records=[item.model_dump(mode="json") for item in discovered],
                    nested_sitemaps=nested,
                )
        except Exception as exc:
            report_error(provider, normalized, exc)
            try:
                state = database.get_discovery_source_state(company.company_id, normalized) if database else {}
                discovered = cached_candidates(state)
                nested = state.get("nested_sitemaps", [])
            except Exception:
                discovered, nested = [], []
        for item in discovered:
            _merge_candidate(candidates, item)
            if len(candidates) >= max_candidates:
                break
        sitemap_entries += len(discovered) + len(nested)
        if nested and company.discovery_config.follow_nested_sitemaps and depth < max_sitemap_depth:
            for record in nested:
                if sitemap_entries >= max_sitemap_urls:
                    break
                try:
                    raw_group = record.get("content_group", "other")
                    group = raw_group if raw_group in {
                        "news", "press_releases", "media_coverage", "blogs", "insights",
                        "events", "leadership", "reports", "case_studies", "whitepapers", "other",
                    } else "other"
                    raw_mode = record.get("processing_mode")
                    mode = raw_mode if raw_mode in {
                        "article_discovery", "article_discovery_prefilter", "profile_change_monitoring",
                    } else _processing_mode(group)
                    nested_config = SitemapSourceConfig(
                        url=record["url"],
                        content_group=group,
                        processing_mode=mode,
                        needs_review=record.get("needs_review", True),
                    )
                except Exception as exc:
                    report_error("sitemap", str(record.get("url", "")), exc)
                    continue
                fetch_source(
                    str(nested_config.url), "sitemap", sitemap_parser,
                    config=nested_config, depth=depth + 1,
                )

    def sitemap_parser(document, state, config):
        root_name, nested_pairs, found = _parse_sitemap(
            document.content, document.final_url, config,
            first_seen=not bool(state.get("checked_at")), cutoff=cutoff,
            max_urls=max(1, max_sitemap_urls - sitemap_entries),
        )
        nested_records = [
            {
                "url": location,
                "content_group": group if group != "other" else _content_group(location),
                "processing_mode": mode or _processing_mode(
                    group if group != "other" else _content_group(location),
                ),
                "needs_review": review,
            }
            for location, group, mode, review in nested_pairs
        ]
        return found, nested_records if root_name == "sitemapindex" else []

    discovery = company.discovery_config
    configured_feeds = {str(item.url): item for item in discovery.feed_sources if item.enabled}
    feed_urls = list(dict.fromkeys([str(url) for url in company.rss_feeds] + list(configured_feeds)))
    for feed_url in feed_urls:
        feed_config = configured_feeds.get(feed_url)

        def feed_parser(document, state, _config, source_config=feed_config):
            found = _parse_feed(
                document.content, document.final_url,
                first_seen=not bool(state.get("checked_at")), cutoff=cutoff,
                content_group=source_config.content_group if source_config else None,
                needs_review=source_config.needs_review if source_config else True,
            )
            return found, []

        fetch_source(feed_url, "rss_or_atom", feed_parser)
        if len(candidates) >= max_candidates:
            return list(candidates.values())

    if discovery.discover_sitemaps_from_robots:
        if discovery.robots_url:
            robots_url = str(discovery.robots_url)
        elif company.main_website:
            home = urlsplit(str(company.main_website))
            robots_url = urlunsplit((home.scheme, home.netloc, "/robots.txt", "", ""))
        else:
            robots_url = ""
        if robots_url:
            try:
                robots_doc, robots_state = _fetch_with_source_state(robots_url, database, company)
                if robots_doc.status_code == 304:
                    sitemap_urls = robots_state.get("robots_sitemaps", [])
                else:
                    text = robots_doc.content.decode("utf-8", errors="replace")
                    sitemap_urls = [
                        match.group(1).strip()
                        for line in text.splitlines()
                        if (match := re.match(r"^\s*sitemap\s*:\s*(\S+)", line, re.I))
                    ]
                    old = {_canonical_url(value) for value in robots_state.get("robots_sitemaps", [])}
                    current = {_canonical_url(value) for value in sitemap_urls}
                    configured = {_canonical_url(str(value)) for value in discovery.sitemap_index_urls}
                    configured.update(
                        _canonical_url(str(item.url))
                        for item in discovery.sitemap_sources if item.enabled
                    )
                    if on_source_inventory and (current != old or current != configured):
                        on_source_inventory({
                            "company_id": company.company_id,
                            "robots_url": robots_url,
                            "newly_declared": sorted(current - old),
                            "no_longer_declared": sorted(old - current),
                            "declared_but_not_configured": sorted(current - configured),
                            "configured_but_not_declared": sorted(configured - current),
                        })
                    _save_source_state(
                        database, company, robots_url, robots_doc,
                        robots_sitemaps=sitemap_urls, candidate_records=[], nested_sitemaps=[],
                    )
                for sitemap_url in sitemap_urls:
                    if sitemap_entries >= max_sitemap_urls:
                        break
                    fetch_source(sitemap_url, "sitemap", sitemap_parser)
            except Exception as exc:
                report_error("robots", robots_url, exc)

    for sitemap_url in discovery.sitemap_index_urls:
        fetch_source(str(sitemap_url), "sitemap", sitemap_parser)
    for sitemap_config in discovery.sitemap_sources:
        if sitemap_config.enabled:
            fetch_source(str(sitemap_config.url), "sitemap", sitemap_parser, config=sitemap_config)
    for updates_url in company.updates_website:
        page_url = str(updates_url)

        def html_parser(document, _state, _config):
            return _parse_html_listing(document, document.final_url), []

        fetch_source(page_url, "company_updates_page", html_parser)
        if len(candidates) >= max_candidates:
            break

    provider_settings = SETTINGS.providers
    query = _search_query_for_company(company)
    jobs = {}
    if len(candidates) < max_candidates:
        if getattr(provider_settings, "enable_google_news_rss", False):
            jobs["google_news_rss"] = lambda: _google_news_candidates(company, query, cutoff)
        for provider, enabled in (
            ("ddgs_news", getattr(provider_settings, "enable_ddgs_news", False)),
            ("ddgs_text", getattr(provider_settings, "enable_ddgs_text", False)),
        ):
            if enabled:
                jobs[provider] = lambda provider=provider: _ddgs_candidates(
                    provider,
                    query,
                    cutoff,
                    company.region,
                )

    search_results: dict[str, list[ArticleCandidate]] = {}
    if jobs:
        workers = max(1, min(len(jobs), getattr(provider_settings, "provider_concurrency", 3)))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="discovery-provider") as pool:
            futures = {pool.submit(job): provider for provider, job in jobs.items()}
            for future in as_completed(futures):
                provider = futures[future]
                try:
                    search_results[provider] = future.result()
                except Exception as exc:
                    report_error(provider, "https://news.google.com/" if provider == "google_news_rss"
                                 else "https://duckduckgo.com/", exc)
    ordered = list(candidates.values())
    for provider in ("google_news_rss", "ddgs_news", "ddgs_text"):
        ordered.extend(search_results.get(provider, []))
    return _deduplicate_story_candidates(ordered)[:max_candidates]


_REGION_LOCALE: dict[str, tuple[str, str, str]] = {
    "US": ("en-US", "US", "US:en"),
    "KSA": ("en-SA", "SA", "SA:en"),
    "UAE": ("en-AE", "AE", "AE:en"),
    "India": ("en-IN", "IN", "IN:en"),
    "Japan": ("en-JP", "JP", "JP:en"),
}
_DDGS_REGION: dict[str, str] = {
    "US": "us-en",
    "KSA": "sa-en",
    "UAE": "ae-en",
    "India": "in-en",
    "Japan": "jp-en",
}
_SUPPORTED_DDGS_VERSION = "9.16.3"
