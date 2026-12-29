from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from contextlib import closing
from datetime import UTC, datetime
from typing import Protocol

import numpy as np

from .config import SETTINGS
from .database import Database
from .embeddings import SentenceTransformerEmbedder
from .logging_utils import configure_logging, safe_log_url, safe_source_url
from .models import (
    ArticleCandidate,
    ArticleCategory,
    ArticleMetadata,
    ArticleRecord,
    CompetitorProfile,
    ReviewStatus,
)
from .secure_ingestion import FetchSecurityError, extract_untrusted_text, fetch_document
from .sources import discover_candidates
from .vector_store import create_vector_store

_CATEGORY_KEYWORDS = {
    ArticleCategory.BUSINESS_STRATEGIC: (
        "acquisition",
        "merger",
        "strategy",
        "expansion",
        "investment",
    ),
    ArticleCategory.SERVICE_CAPABILITY: (
        "launches",
        "service",
        "capability",
        "platform",
        "offering",
    ),
    ArticleCategory.CLIENT_MARKET_WINS: (
        "contract",
        "client",
        "award",
        "wins",
        "partnership",
    ),
    ArticleCategory.TALENT_LEADERSHIP: (
        "appoints",
        "appointed",
        "ceo",
        "leadership",
        "hired",
    ),
    ArticleCategory.TECHNOLOGY_INNOVATION: (
        "technology",
        "innovation",
        "ai",
        "patent",
        "digital",
    ),
    ArticleCategory.BUSINESS_PERFORMANCE: (
        "revenue",
        "profit",
        "growth",
        "earnings",
        "results",
    ),
}
_IMPACT_KEYWORDS = {
    9: ("acquires", "acquisition", "merger", " ipo", "bankruptcy", "major contract"),
    7: (
        "launches",
        "expands",
        "investment",
        "partnership",
        "appoints",
        "wins contract",
    ),
    5: ("announces", "opens", "hiring", "new service", "revenue", "growth"),
}


class ArticleEmbedder(Protocol):
    def encode_one(self, text: str) -> np.ndarray: ...


class VectorStore(Protocol):
    def upsert(
        self,
        subject_type: str,
        subject_id: str,
        vector: np.ndarray,
    ) -> None: ...

    def search(self, subject_type: str, query: np.ndarray, limit: int = 10) -> list[
        dict
    ]: ...


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _updates_website_for_storage(company: CompetitorProfile) -> str | None:
    if not company.updates_website:
        return None
    return json.dumps([str(url) for url in company.updates_website], ensure_ascii=False)


def _content_hash(text: str) -> str:
    return hashlib.sha256(_normalize_text(text).casefold().encode("utf-8")).hexdigest()


def _candidate_metadata_fingerprint(candidate: ArticleCandidate) -> str:
    payload = "\n".join((
        candidate.title,
        candidate.summary,
        candidate.published_at.isoformat() if candidate.published_at else "",
        candidate.updated_at.isoformat() if candidate.updated_at else "",
        candidate.content_group,
    ))
    return hashlib.sha256(
        _normalize_text(payload).casefold().encode("utf-8"),
    ).hexdigest()


def _candidate_metadata_relevance(
    candidate: ArticleCandidate, vector_store: VectorStore,
    embedder: ArticleEmbedder,
) -> float | None:
    metadata_text = _normalize_text(f"{candidate.title}\n{candidate.summary}")
    if len(metadata_text) < 80:
        return None
    matches = vector_store.search(
        "seed_offering",
        embedder.encode_one(metadata_text),
        limit=1,
    )
    return matches[0]["score"] if matches else None


def _classify(text: str) -> tuple[ArticleCategory, int, str]:
    lowered = text.casefold()
    category = max(
        _CATEGORY_KEYWORDS,
        key=lambda item: sum(
            keyword in lowered for keyword in _CATEGORY_KEYWORDS[item]
        ),
    )
    # No matched impact terms means uncertain/moderate, not proof of no impact.
    impact = 4
    for score, keywords in _IMPACT_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            impact = max(impact, score)
    label = (
        "Critical" if impact >= 9 else "High" if impact >= 7 else "Moderate" if
        impact >= 4 else "No Risk"
    )
    return category, impact, label


def _seed_offerings(profile: dict) -> list[tuple[str, str]]:
    rows = []
    for offering in profile.get("core_offerings", []):
        segment = offering.get("segment", "")
        capabilities = offering.get("capabilities", [])
        if segment:
            rows.append((segment, f"{segment}. " + ". ".join(capabilities)))
        rows.extend(
            (segment, capability) for capability in capabilities if
            segment and capability
        )
    return rows


def _ensure_seed_vectors(
    seed_profile: dict, embedder: SentenceTransformerEmbedder,
    vector_store: VectorStore,
) -> None:
    offerings = _seed_offerings(seed_profile)
    if not offerings:
        raise ValueError(
            "Seed profile has no offerings/capabilities to score relevance against",
        )
    existing = vector_store.search(
        "seed_offering",
        embedder.encode_one(offerings[0][1]),
        limit=1,
    )
    if existing:
        return
    for start in range(0, len(offerings), SETTINGS.vector.batch_size):
        batch = offerings[start:start + SETTINGS.vector.batch_size]
        vectors = embedder.encode([text for _, text in batch])
        for offset, ((segment, _), vector) in enumerate(zip(batch, vectors)):
            item_id = f"{start + offset}:{segment}"
            vector_store.upsert("seed_offering", item_id, vector)


def _log(
    database: Database, logger: logging.Logger, run_id: int, level: str,
    event: str, message: str, **details,
) -> None:
    details = dict(details)
    if details.get("url"):
        details["url"] = safe_log_url(str(details["url"]))
    database.log_event(run_id, level, event, message, details)
    log_method = getattr(logger, level.lower(), logger.info)
    log_method(message, extra={"event": event, "run_id": run_id, **details})


def _store_candidate(
    candidate: ArticleCandidate, company: CompetitorProfile, run_id: int,
    database: Database, vector_store: VectorStore,
    embedder: ArticleEmbedder, logger: logging.Logger,
    counts: dict[str, int],
) -> bool:
    url = str(candidate.url)
    counts["fetched"] += 1
    _log(
        database,
        logger,
        run_id,
        "INFO",
        "candidate_fetch_started",
        "Fetching candidate article",
        company=company.name,
        provider=candidate.provider,
        url=url,
    )
    try:
        candidate_urls: list[str] = list(
            dict.fromkeys([
                str(candidate.url),
                *(str(alternate) for alternate in candidate.alternate_urls[:5]),
            ]),
        )
        document = None
        blocks = []
        text = ""
        last_fetch_error: Exception | None = None
        for attempt_url in candidate_urls:
            try:
                document = fetch_document(attempt_url)
                blocks = extract_untrusted_text(document)
                text = _normalize_text("\n".join(block.text for block in blocks))
                if not text:
                    raise FetchSecurityError("No article text extracted")
                if attempt_url != url:
                    _log(
                        database,
                        logger,
                        run_id,
                        "WARNING",
                        "candidate_alternate_url_used",
                        "Primary candidate URL failed; a deduplicated alternate was "
                        "fetched",
                        company=company.name,
                        provider=candidate.provider,
                        url=attempt_url,
                        details={
                            "primary_error_type": type(
                                last_fetch_error,
                            ).__name__ if last_fetch_error else None,
                        },
                    )
                url = attempt_url
                break
            except Exception as fetch_error:
                last_fetch_error = fetch_error
                if attempt_url != candidate_urls[-1]:
                    continue
        if document is None or not text:
            raise FetchSecurityError(
                "All candidate URLs failed secure retrieval or extraction",
            ) from last_fetch_error
        stored_url = safe_source_url(url)
        title = candidate.title.strip() or next(
            (block.text for block in blocks if
                block.element_type in {"title", "h1", "h2"}),
            "Untitled article",
        )
        article_vector = embedder.encode_one(f"{title}\n{text}")
        seed_matches = vector_store.search("seed_offering", article_vector, limit=1)
        relevance_score = seed_matches[0]["score"] if seed_matches else 0.0

        if relevance_score < SETTINGS.thresholds.relevance_discard:
            counts["discarded"] += 1
            _log(
                database,
                logger,
                run_id,
                "INFO",
                "article_discarded_irrelevant",
                "Article was below the relevance review threshold",
                company=company.name,
                provider=candidate.provider,
                url=url,
                details={"relevance_score": relevance_score},
            )
            return True

        category, impact_score, impact_label = _classify(text)
        if impact_score <= 3:
            counts["discarded"] += 1
            _log(
                database,
                logger,
                run_id,
                "INFO",
                "article_discarded_no_risk",
                "Article was classified as no-risk/low impact",
                company=company.name,
                provider=candidate.provider,
                url=url,
                details={"impact_score": impact_score},
            )
            return True

        content_hash = _content_hash(text)
        existing_hash = database.find_article_by_hash(content_hash, company.name)
        if existing_hash:
            database.attach_duplicate_source(
                existing_hash["article_id"],
                content_hash,
                stored_url,
                candidate.provider,
                1.0,
                "exact_duplicate",
            )
            counts["duplicates"] += 1
            _log(
                database, logger, run_id, "INFO", "exact_duplicate_found",
                "Exact duplicate linked to its canonical article", company=company.name,
                provider=candidate.provider, url=url,
                article_id=existing_hash["article_id"], details={"score": 1.0},
            )
            return True

        vector_subject_type = f"article:{company.company_id}"
        near_matches = vector_store.search(vector_subject_type, article_vector, limit=1)
        near = near_matches[0] if near_matches else None
        if near and near["score"] >= SETTINGS.thresholds.duplicate_confirm:
            database.attach_duplicate_source(
                near["subject_id"],
                content_hash,
                stored_url,
                candidate.provider,
                near["score"],
                "semantic_duplicate",
            )
            counts["duplicates"] += 1
            _log(
                database,
                logger,
                run_id,
                "INFO",
                "semantic_duplicate_found",
                "Likely rephrased duplicate linked to canonical article",
                company=company.name,
                provider=candidate.provider,
                url=url,
                article_id=near["subject_id"],
                details={"similarity_score": near["score"]},
            )
            return True

        if len(text) >= 1200:
            best_text_match: tuple[str, str, str] | None = None
            best_text_score = 0.0
            for existing in database.get_recent_article_texts(company.name, limit=1000):
                existing_text = str(existing.get("normalized_text", ""))
                if len(existing_text) >= 1200:
                    similarity = _article_text_similarity(text, existing_text)
                    if similarity > best_text_score:
                        best_text_score = similarity
                        best_text_match = (
                            str(existing["article_id"]),
                            str(existing["content_hash"]),
                            existing_text,
                        )
            if best_text_match and best_text_score >= SETTINGS.thresholds.duplicate_confirm:
                canonical_id, _, _ = best_text_match
                database.attach_duplicate_source(
                    canonical_id,
                    content_hash,
                    stored_url,
                    candidate.provider,
                    best_text_score,
                    "syndicated_text_duplicate",
                )
                counts["duplicates"] += 1
                _log(
                    database,
                    logger,
                    run_id,
                    "INFO",
                    "syndicated_text_duplicate_found",
                    "Near-identical full text matched a stored syndicated copy",
                    company=company.name,
                    provider=candidate.provider,
                    url=url,
                    article_id=canonical_id,
                    details={"similarity_score": best_text_score},
                )
                return True

        needs_review = (
            candidate.needs_review
            or candidate.historical_backfill
            or candidate.content_group in {
                "reports",
                "case_studies",
                "whitepapers",
                "other",
            }
            or relevance_score < SETTINGS.thresholds.relevance_keep
            or impact_score <= SETTINGS.thresholds.moderate_impact_review
            or bool(near and near["score"] >= SETTINGS.thresholds.duplicate_review)
            or any(
            "prompt_injection_suspected" in [flag.value for flag in
                block.security_flags] for block in blocks
        )
        )
        review_status = (
            ReviewStatus.PENDING if needs_review else ReviewStatus.NOT_REQUIRED
        )
        metadata = ArticleMetadata(
            company_name=company.name,
            region=company.region,
            competitor_bucket=company.competitor_bucket,
            segment=seed_matches[0]["subject_id"].split(":", 1)[
                -1
            ] if seed_matches else None,
            article_category=category,
            impact_score=impact_score,
            impact_label=impact_label,
            source_urls=[stored_url],
            source_date=candidate.published_at,
            fetched_at=datetime.now(UTC),
            review_status=review_status,
            confidence=relevance_score,
            extra={
                "provider": candidate.provider,
                "discovery_providers": sorted(
                    set(candidate.discovery_providers or [candidate.provider]),
                ),
                "content_group": candidate.content_group,
                "processing_mode": candidate.processing_mode,
                "discovery_sources": [safe_source_url(str(source)) for source in
                    candidate.discovery_sources],
                "alternate_candidate_urls": [safe_source_url(str(source)) for source in
                    candidate.alternate_urls],
                "candidate_summary": candidate.summary[:1000],
                "candidate_publisher": candidate.publisher,
                "historical_backfill": candidate.historical_backfill,
                "source_unverified": candidate.needs_review,
                "requested_url": safe_source_url(url),
                "final_url": safe_source_url(document.final_url),
                "content_type": document.content_type,
                "security_flags": sorted(
                    {flag.value for block in blocks for flag in block.security_flags},
                ),
                "embedding_model": SETTINGS.vector.model_name,
                "relevance_score": relevance_score,
            },
        )
        article = ArticleRecord(
            article_id=str(uuid.uuid4()),
            title=title[:1000],
            normalized_text=text,
            metadata=metadata,
            content_blocks=blocks,
        )
        canonical_id = database.insert_article(
            article,
            content_hash,
            relevance_score,
            candidate.provider,
            stored_url,
            article_vector,
            SETTINGS.vector.dimensions,
            SETTINGS.vector.model_name,
            vector_subject_type,
        )
        if canonical_id:
            database.attach_duplicate_source(
                canonical_id,
                content_hash,
                stored_url,
                candidate.provider,
                1.0,
                "exact_duplicate",
            )
            counts["duplicates"] += 1
            _log(
                database,
                logger,
                run_id,
                "INFO",
                "exact_duplicate_race_resolved",
                "Concurrent exact duplicate linked to its canonical article",
                company=company.name,
                provider=candidate.provider,
                url=url,
                article_id=canonical_id,
                details={"score": 1.0},
            )
            return True
        counts["stored"] += 1

        if needs_review:
            counts["review"] += 1
            reasons = []
            if candidate.needs_review:
                reasons.append("discovery source requires verification")
            if candidate.historical_backfill:
                reasons.append("historical backfill candidate")
            if candidate.content_group in {
                "reports",
                "case_studies",
                "whitepapers",
                "other",
            }:
                reasons.append(
                    f"lower-priority content group: {candidate.content_group}",
                )
            if relevance_score < SETTINGS.thresholds.relevance_keep:
                reasons.append("relevance confidence is below the keep threshold")
            if impact_score <= SETTINGS.thresholds.moderate_impact_review:
                reasons.append("impact is within the configured review band")
            if near and near["score"] >= SETTINGS.thresholds.duplicate_review:
                database.add_duplicate_review(
                    article.article_id, near["subject_id"], near["score"],
                    "possible semantic duplicate",
                )
                reasons.append("possible semantic duplicate")
            if any(
                    "prompt_injection_suspected" in [flag.value for flag in
                        block.security_flags] for block in blocks
            ):
                reasons.append("prompt-injection-like text detected")
            if reasons and not (
                    near and near["score"] >= SETTINGS.thresholds.duplicate_review):
                with closing(database.connect()) as connection:
                    connection.execute(
                        "INSERT INTO review_items(article_id, reason) VALUES (?, ?)",
                        (article.article_id, "; ".join(reasons)),
                    )
                    connection.commit()
        else:
            database.log_event(
                run_id, "INFO", "article_approved_automatically",
                "Article passed configured relevance and impact rules",
                {"article_id": article.article_id},
            )
        _log(
            database,
            logger,
            run_id,
            "INFO",
            "article_stored",
            "Article stored with classification and review status",
            company=company.name,
            provider=candidate.provider,
            url=url,
            article_id=article.article_id,
            outcome=review_status.value,
            details={
                "relevance_score": relevance_score,
                "impact_score": impact_score,
                "category": category.value,
                "duplicate_similarity": near["score"] if near else None,
            },
        )
        return True
    except Exception as exc:
        counts["discarded"] += 1
        _log(
            database, logger, run_id, "ERROR", "candidate_processing_failed",
            "Candidate could not be safely fetched or processed", company=company.name,
            provider=candidate.provider, url=url,
            details={"error_type": type(exc).__name__},
        )
        return False


def _article_text_similarity(left: str, right: str, shingle_words: int = 5) -> float:
    """Conservative Jaccard similarity over word shingles for syndicated copies."""
    left_words = re.findall(r"\w+", _normalize_text(left).casefold())
    right_words = re.findall(r"\w+", _normalize_text(right).casefold())
    if min(len(left_words), len(right_words)) < shingle_words:
        return 0.0
    length_ratio = min(len(left_words), len(right_words)) / max(len(left_words), len(right_words))
    if length_ratio < 0.75:
        return 0.0
    left_shingles = {
        tuple(left_words[index:index + shingle_words])
        for index in range(len(left_words) - shingle_words + 1)
    }
    right_shingles = {
        tuple(right_words[index:index + shingle_words])
        for index in range(len(right_words) - shingle_words + 1)
    }
    if not left_shingles or not right_shingles:
        return 0.0
    return len(left_shingles & right_shingles) / len(left_shingles | right_shingles)


def run_candidate_url(
    company: CompetitorProfile, seed_profile: dict, url: str,
    title: str = "", provider: str = "manual",
) -> dict[str, int]:
    database = Database.from_settings()
    database.initialize()
    vector_store = create_vector_store(
        database,
        SETTINGS.vector.dimensions,
        SETTINGS.vector.model_name,
    )
    embedder = SentenceTransformerEmbedder(
        SETTINGS.vector.model_name,
        SETTINGS.vector.dimensions,
        SETTINGS.vector.normalize_embeddings,
    )
    logger = configure_logging()
    run_id = database.start_fetch_run(company.name, provider)
    counts = {"fetched": 0, "discarded": 0, "duplicates": 0, "review": 0, "stored": 0}
    try:
        seed_company_id = f"seed:{seed_profile.get('firm_name', 'seed').casefold()}"
        database.upsert_company(
            seed_company_id, seed_profile.get("firm_name", "Seed company"), "seed",
            seed_profile, seed_profile.get("core_offerings", []),
            main_website=seed_profile.get("website"),
        )
        database.upsert_company(
            company.company_id,
            company.name,
            "competitor",
            company.model_dump(mode="json"),
            [offering.model_dump(mode="json") for offering in company.offerings],
            region=company.region,
            competitor_bucket=company.competitor_bucket.value,
            headquarters=company.headquarters,
            employee_count=company.employee_count,
            main_website=str(company.main_website) if company.main_website else None,
            updates_website=_updates_website_for_storage(company),
        )
        _ensure_seed_vectors(seed_profile, embedder, vector_store)
        candidate = ArticleCandidate(url=url, provider=provider, title=title)
        _store_candidate(
            candidate,
            company,
            run_id,
            database,
            vector_store,
            embedder,
            logger,
            counts,
        )
        database.finish_fetch_run(run_id, counts)
    except Exception as exc:
        counts["discarded"] += 1
        database.finish_fetch_run(run_id, counts, status="failed")
        _log(
            database,
            logger,
            run_id,
            "ERROR",
            "fetch_run_failed",
            "Manual candidate run failed",
            company=company.name,
            provider=provider,
            url=url,
            details={"error_type": type(exc).__name__},
        )
    return counts


def run_company(
    company: CompetitorProfile,
    seed_profile: dict,
    limit: int | None = None,
) -> dict[str, int]:
    database = Database.from_settings()
    database.initialize()
    vector_store = create_vector_store(
        database,
        SETTINGS.vector.dimensions,
        SETTINGS.vector.model_name,
    )
    embedder = SentenceTransformerEmbedder(
        SETTINGS.vector.model_name,
        SETTINGS.vector.dimensions,
        SETTINGS.vector.normalize_embeddings,
    )
    logger = configure_logging()
    run_id = database.start_fetch_run(company.name, "rss_and_updates")
    counts = {"fetched": 0, "discarded": 0, "duplicates": 0, "review": 0, "stored": 0}
    try:
        seed_company_id = f"seed:{seed_profile.get('firm_name', 'seed').casefold()}"
        database.upsert_company(
            seed_company_id, seed_profile.get("firm_name", "Seed company"), "seed",
            seed_profile, seed_profile.get("core_offerings", []),
            main_website=seed_profile.get("website"),
        )
        database.upsert_company(
            company.company_id,
            company.name,
            "competitor",
            company.model_dump(mode="json"),
            [offering.model_dump(mode="json") for offering in company.offerings],
            region=company.region,
            competitor_bucket=company.competitor_bucket.value,
            headquarters=company.headquarters,
            employee_count=company.employee_count,
            main_website=str(company.main_website) if company.main_website else None,
            updates_website=_updates_website_for_storage(company),
        )
        _ensure_seed_vectors(seed_profile, embedder, vector_store)

        def discovery_error(provider: str, source_url: str, error: Exception) -> None:
            _log(
                database,
                logger,
                run_id,
                "ERROR",
                "source_discovery_failed",
                "Configured source failed; continuing with other sources",
                company=company.name,
                provider=provider,
                url=source_url,
                details={"error_type": type(error).__name__},
            )

        def source_inventory_changed(inventory: dict[str, object]) -> None:
            _log(
                database,
                logger,
                run_id,
                "INFO",
                "robots_sitemap_inventory_observed",
                "Observed robots sitemap declarations and compared them with "
                "configured sources",
                company=company.name,
                url=inventory.get("robots_url"),
                details=inventory,
            )

        candidates = discover_candidates(
            company,
            max_candidates=min(
                limit if limit is not None else
                SETTINGS.fetch.max_candidates_per_company,
                SETTINGS.fetch.max_candidates_per_company,
            ),
            on_error=discovery_error,
            on_source_inventory=source_inventory_changed,
            database=database,
        )
        _log(
            database, logger, run_id, "INFO", "candidate_discovery_complete",
            "Candidate discovery completed", company=company.name,
            details={"candidate_count": len(candidates)},
        )
        fetch_attempted = 0
        for candidate in candidates:
            if fetch_attempted >= SETTINGS.fetch.max_article_fetches_per_run or fetch_attempted >= SETTINGS.fetch.max_article_fetches_per_company:

                counts["discarded"] += 1
                _log(
                    database, logger, run_id, "INFO", "candidate_fetch_cap_reached",
                    "Per-run article fetch cap reached",
                    company=company.name,
                    provider=candidate.provider,
                    url=str(candidate.url),
                )
                continue

            candidate_url = str(candidate.url)
            fingerprint = _candidate_metadata_fingerprint(candidate)
            candidate_state = database.get_candidate_state(
                company.company_id,
                candidate_url,
            )
            if candidate_state.get(
                    "metadata_fingerprint",
            ) == fingerprint and candidate_state.get("processed_at"):
                continue

            if candidate.processing_mode == "profile_change_monitoring":
                _log(
                    database,
                    logger,
                    run_id,
                    "INFO",
                    "profile_change_candidate_retained",
                    "Leadership/profile sitemap entry retained for separate monitoring",
                    company=company.name,
                    provider=candidate.provider,
                    url=candidate_url,
                    title=candidate.title,
                    content_group=candidate.content_group,
                )
                database.save_candidate_state(
                    company.company_id, candidate_url, {
                        "metadata_fingerprint": fingerprint,
                        "checked_at": datetime.now(UTC).isoformat(),
                        "processed_at": datetime.now(UTC).isoformat(),
                        "status": "profile_change_monitoring",
                    },
                )
                continue

            preflight_score = _candidate_metadata_relevance(
                candidate,
                vector_store,
                embedder,
            )
            if (preflight_score is not None and preflight_score <
                    SETTINGS.thresholds.relevance_discard):
                _log(
                    database,
                    logger,
                    run_id,
                    "INFO",
                    "candidate_metadata_uncertain",
                    "Headline/summary metadata is weakly matched; preserving "
                    "candidate for full article assessment",
                    company=company.name,
                    provider=candidate.provider,
                    url=candidate_url,
                    details={
                        "preflight_relevance": preflight_score,
                        "source_requires_review": candidate.needs_review,
                    },
                )
                if not candidate.needs_review:
                    database.save_candidate_state(
                        company.company_id, candidate_url, {
                            "metadata_fingerprint": fingerprint,
                            "checked_at": datetime.now(UTC).isoformat(),
                            "processed_at": datetime.now(UTC).isoformat(),
                            "status": "metadata_prefilter_discarded",
                            "preflight_relevance": preflight_score,
                        },
                    )
                    counts["discarded"] += 1
                    continue

            fetch_attempted += 1
            processed = _store_candidate(
                candidate,
                company,
                run_id,
                database,
                vector_store,
                embedder,
                logger,
                counts,
            )
            if processed:
                database.save_candidate_state(
                    company.company_id, candidate_url, {
                        "metadata_fingerprint": fingerprint,
                        "checked_at": datetime.now(UTC).isoformat(),
                        "processed_at": datetime.now(UTC).isoformat(),
                        "status": "processed",
                        "preflight_relevance": preflight_score,
                    },
                )
        database.finish_fetch_run(run_id, counts)
    except Exception as exc:
        counts["discarded"] += 1
        database.finish_fetch_run(run_id, counts, status="failed")
        _log(
            database,
            logger,
            run_id,
            "ERROR",
            "fetch_run_failed",
            "Company fetch run failed",
            company=company.name,
            details={"error_type": type(exc).__name__},
        )
    return counts


def run_enabled_competitors(
    seed_profile: dict, company_ids: set[str] | None = None,
    limit: int | None = None,
) -> dict[str, dict[str, int]]:
    from . import load_seed_profiles

    _, raw_competitors = load_seed_profiles()
    competitors = [CompetitorProfile.model_validate(row) for row in raw_competitors]
    selected = [
        company for company in competitors
        if company.enabled and (
                company_ids is None
                or company.company_id.casefold() in company_ids
                or company.name.casefold() in company_ids
        )
    ]
    return {company.name: run_company(company, seed_profile, limit) for company in
        selected}