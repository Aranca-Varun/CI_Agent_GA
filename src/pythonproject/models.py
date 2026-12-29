from datetime import UTC, date, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    field_validator,
    model_validator,
)


class CompetitorBucket(str, Enum):
    DIRECT = "direct"
    ADJACENT = "adjacent"
    EMERGING = "emerging"


class ArticleCategory(str, Enum):
    BUSINESS_STRATEGIC = "Business & Strategic Moves"
    SERVICE_CAPABILITY = "Service & Capability Developments"
    CLIENT_MARKET_WINS = "Client & Market Wins"
    TALENT_LEADERSHIP = "Talent & Leadership"
    TECHNOLOGY_INNOVATION = "Technology & Innovation"
    BUSINESS_PERFORMANCE = "Business Performance & Positioning"


class ReviewStatus(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    PENDING = "pending"
    NOT_REQUIRED = "not_required"


class BaseSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class CompanyOffering(BaseSchema):
    segment: str = Field(min_length=2)
    capabilities: list[str] = Field(default_factory=list)


ContentGroup = Literal[
    "news", "press_releases", "media_coverage", "blogs", "insights", "events",
    "leadership", "reports", "case_studies", "whitepapers", "other",
]
ProcessingMode = Literal[
    "article_discovery", "article_discovery_prefilter", "profile_change_monitoring",
]


class FeedSourceConfig(BaseSchema):
    url: HttpUrl
    content_group: ContentGroup = "other"
    enabled: bool = True
    needs_review: bool = True


class SitemapSourceConfig(BaseSchema):
    url: HttpUrl
    content_group: ContentGroup = "other"
    processing_mode: ProcessingMode = "article_discovery_prefilter"
    enabled: bool = True
    needs_review: bool = True


class DiscoveryConfig(BaseSchema):
    robots_url: HttpUrl | None = None
    sitemap_index_urls: list[HttpUrl] = Field(default_factory=list)
    feed_sources: list[FeedSourceConfig] = Field(default_factory=list)
    sitemap_sources: list[SitemapSourceConfig] = Field(default_factory=list)
    discover_sitemaps_from_robots: bool = True
    follow_nested_sitemaps: bool = True
    respect_robots_txt: bool = True


class SeedCompanyProfile(BaseSchema):
    firm_name: str = Field(min_length=2)
    practice_name: str | None = None
    practice_head: str | None = None
    source_url: HttpUrl
    overview: str = ""
    core_offerings: list[CompanyOffering] = Field(default_factory=list)
    priority_industries: list[str] = Field(default_factory=list)
    target_geographies: list[str] = Field(default_factory=list)


class CompetitorProfile(BaseSchema):
    company_id: str = Field(min_length=2)
    name: str = ""
    region: str = ""
    competitor_bucket: CompetitorBucket
    employee_count: int | None = Field(default=None, ge=1)
    employee_band_min: int | None = Field(default=None, ge=0)
    employee_band_max: int | None = Field(default=None, ge=0)
    headquarters: str = ""
    main_website: HttpUrl | None = None
    updates_website: list[HttpUrl] = Field(default_factory=list)
    rss_feeds: list[HttpUrl] = Field(default_factory=list)
    api_sources: list[HttpUrl] = Field(default_factory=list)
    discovery_config: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    offerings: list[CompanyOffering] = Field(default_factory=list)
    relevant_segments: list[str] = Field(default_factory=list)
    known_aliases: list[str] = Field(default_factory=list)
    enabled: bool = False
    source_priority: int = Field(default=100, ge=1, le=1000)
    last_verified: date | None = None
    notes: str = ""

    @field_validator("updates_website", mode="before")
    @classmethod
    def normalize_updates_websites(cls, value):
        if value is None or value == "":
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [url for url in value if url not in (None, "")]
        return value

    @field_validator("competitor_bucket", mode="before")
    @classmethod
    def normalize_competitor_bucket(cls, value):
        return value.lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_enabled_profile(self):
        if self.enabled and (not self.name or self.main_website is None):
            raise ValueError("Enabled competitors require a name and main website")
        if (self.employee_band_min is not None and self.employee_band_max is not None
                and self.employee_band_min > self.employee_band_max):
            raise ValueError("employee_band_min cannot exceed employee_band_max")
        return self


class CompetitorRegistry(BaseSchema):
    competitors: list[CompetitorProfile]

    @model_validator(mode="after")
    def validate_unique_company_ids(self):
        ids = [company.company_id.casefold() for company in self.competitors]
        if len(ids) != len(set(ids)):
            raise ValueError("Competitor company_id values must be unique")
        return self


class ContentSecurityFlag(str, Enum):
    PROMPT_INJECTION_SUSPECTED = "prompt_injection_suspected"
    ACTIVE_CONTENT_REMOVED = "active_content_removed"
    PDF_WITHOUT_TEXT = "pdf_without_text"


class ArticleTextBlock(BaseSchema):
    text: str = Field(min_length=1)
    source_kind: str
    element_type: str = "text"
    page_number: int | None = Field(default=None, ge=1)
    trust_level: str = "untrusted_external"
    security_flags: list[ContentSecurityFlag] = Field(default_factory=list)


class ArticleSource(BaseSchema):
    url: HttpUrl
    provider: str
    published_at: datetime | None = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ArticleCandidate(BaseSchema):
    url: HttpUrl
    provider: str = Field(min_length=1)
    title: str = ""
    summary: str = ""
    publisher: str | None = None
    published_at: datetime | None = None
    updated_at: datetime | None = None
    external_id: str | None = None
    discovered_from: HttpUrl | None = None
    discovery_sources: list[HttpUrl] = Field(default_factory=list)
    discovery_providers: list[str] = Field(default_factory=list)
    alternate_urls: list[HttpUrl] = Field(default_factory=list)
    content_group: ContentGroup = "other"
    processing_mode: ProcessingMode = "article_discovery"
    needs_review: bool = False
    historical_backfill: bool = False


class ArticleMetadata(BaseSchema):
    company_name: str
    region: str | None = None
    competitor_bucket: CompetitorBucket
    segment: str | None = None
    article_category: ArticleCategory
    impact_score: int = Field(ge=0, le=10)
    impact_label: str
    source_urls: list[HttpUrl]
    source_date: datetime | None = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    review_status: ReviewStatus = ReviewStatus.PENDING
    confidence: float = Field(ge=0.0, le=1.0)
    extra: dict[str, Any] = Field(default_factory=dict)


class ArticleRecord(BaseSchema):
    article_id: str
    title: str
    normalized_text: str = Field(min_length=1)
    language: str = "en"
    metadata: ArticleMetadata
    content_blocks: list[ArticleTextBlock] = Field(default_factory=list)


class VectorMatch(BaseSchema):
    subject_type: str
    subject_id: str
    score: float = Field(ge=-1.0, le=1.0)


class FetchRun(BaseSchema):
    company_name: str
    provider: str
    fetched_count: int = 0
    discarded_count: int = 0
    duplicate_count: int = 0
    review_count: int = 0
    stored_count: int = 0
    started_at: datetime
    completed_at: datetime | None = None


class AppSettings(BaseSchema):
    environment: str


class PathSettings(BaseSchema):
    sqlite_database: str
    seed_data_directory: str
    competitor_registry: str
    log_directory: str


class DatabaseSettings(BaseSchema):
    backend: Literal["sqlite", "postgresql"] = "sqlite"
    postgres_dsn_env: str = "COMPETITOR_INTEL_POSTGRES_DSN"
    postgres_admin_dsn_env: str = "COMPETITOR_INTEL_POSTGRES_ADMIN_DSN"


class FetchSettings(BaseSchema):
    request_timeout_seconds: int = Field(gt=0)
    read_timeout_seconds: int = Field(gt=0)
    max_response_bytes: int = Field(gt=0)
    max_pdf_pages: int = Field(gt=0)
    pdf_extraction_timeout_seconds: int = Field(gt=0)
    max_extracted_text_characters: int = Field(gt=0)
    max_candidates_per_company: int = Field(gt=0)
    max_article_fetches_per_run: int = Field(default=30, gt=0)
    max_article_fetches_per_company: int = Field(default=10, gt=0)
    max_redirects: int = Field(ge=0)
    requests_per_minute_per_domain: int = Field(gt=0)
    retry_attempts: int = Field(ge=0)
    retry_backoff_seconds: float = Field(gt=0)
    concurrent_requests: int = Field(gt=0)


class DiscoverySettings(BaseSchema):
    max_sitemap_depth: int = Field(default=3, ge=0, le=10)
    max_sitemap_documents: int = Field(default=50, gt=0, le=1000)
    max_sitemap_urls: int = Field(default=5000, gt=0, le=100000)
    historical_backfill_days: int = Field(default=90, gt=0)


class SecuritySettings(BaseSchema):
    require_https: bool
    block_private_ips: bool
    allow_redirects: bool
    verify_tls: bool
    respect_robots_txt: bool


class ProviderSettings(BaseSchema):
    enable_google_news_rss: bool
    enable_ddgs_news: bool = False
    enable_ddgs_text: bool = False
    ddgs_region: str = "us-en"
    ddgs_safesearch: Literal["on", "moderate", "off"] = "moderate"
    ddgs_timelimit: Literal["d", "w", "m", "y"] | None = "m"
    ddgs_max_results: int = Field(default=20, ge=1, le=100)
    ddgs_timeout_seconds: int = Field(default=10, ge=1, le=60)
    provider_concurrency: int = Field(default=3, ge=1, le=5)


class ThresholdSettings(BaseSchema):
    relevance_discard: float = Field(ge=0, le=1)
    relevance_keep: float = Field(ge=0, le=1)
    relevance_review: float = Field(ge=0, le=1)
    duplicate_confirm: float = Field(ge=0, le=1)
    duplicate_review: float = Field(ge=0, le=1)
    moderate_impact_review: int = Field(ge=0, le=10)
    critical_impact: int = Field(ge=0, le=10)

    @model_validator(mode="after")
    def validate_relevance_order(self):
        if self.relevance_discard > self.relevance_review:
            raise ValueError("relevance_discard cannot exceed relevance_review")
        if self.relevance_review > self.relevance_keep:
            raise ValueError("relevance_review cannot exceed relevance_keep")
        if self.duplicate_review > self.duplicate_confirm:
            raise ValueError("duplicate_review cannot exceed duplicate_confirm")
        return self


class VectorSettings(BaseSchema):
    backend: str
    model_name: str
    dimensions: int = Field(gt=0)
    normalize_embeddings: bool
    batch_size: int = Field(gt=0)


class LoggingSettings(BaseSchema):
    level: str
    json_output: bool
    rotation_megabytes: int = Field(gt=0)
    retention_files: int = Field(gt=0)


class Settings(BaseSchema):
    app: AppSettings
    paths: PathSettings
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    fetch: FetchSettings
    discovery: DiscoverySettings = Field(default_factory=DiscoverySettings)
    security: SecuritySettings
    providers: ProviderSettings
    thresholds: ThresholdSettings
    vector: VectorSettings
    logging: LoggingSettings
