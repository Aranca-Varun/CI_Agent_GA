import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
import time
import numpy as np
from datetime import UTC, datetime


class _PostgresConnection:
    def __init__(self, connection):
        self._connection = connection

    def execute(self, query: str, parameters=()):
        query = query.replace("BEGIN IMMEDIATE", "BEGIN").replace("?", "%s")
        return self._connection.execute(query, parameters)

    def commit(self):
        self._connection.commit()

    def rollback(self):
        self._connection.rollback()

    def close(self):
        self._connection.close()


class Database:
    def __init__(self, path_or_dsn: str | Path, backend: str = "sqlite"):
        if backend not in {"sqlite", "postgresql"}:
            raise ValueError(f"Unsupported database backend: {backend}")
        self.backend = backend
        if backend == "sqlite":
            self.path = Path(path_or_dsn)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.dsn = None
        else:
            self.path = None
            self.dsn = str(path_or_dsn)

    @classmethod
    def from_settings(cls) -> "Database":
        from .config import SETTINGS, project_path

        if SETTINGS.database.backend == "sqlite":
            return cls(project_path(SETTINGS.paths.sqlite_database))
        dsn = os.environ.get(SETTINGS.database.postgres_dsn_env, "").strip()
        if not dsn:
            raise RuntimeError(
                f"PostgreSQL is selected, but environment variable "
                f"{SETTINGS.database.postgres_dsn_env} is not set"
            )
        return cls(dsn, backend="postgresql")

    @classmethod
    def admin_from_settings(cls) -> "Database":
        from .config import SETTINGS

        if SETTINGS.database.backend == "sqlite":
            raise RuntimeError("PostgreSQL administration is unavailable while SQLite is selected")
        dsn = os.environ.get(SETTINGS.database.postgres_admin_dsn_env, "").strip()
        if not dsn:
            raise RuntimeError(
                f"PostgreSQL migrations require environment variable "
                f"{SETTINGS.database.postgres_admin_dsn_env}"
            )
        return cls(dsn, backend="postgresql")

    def connect(self):
        if self.backend == "postgresql":
            try:
                import psycopg
                from psycopg.rows import dict_row
            except ImportError as exc:
                raise RuntimeError("PostgreSQL backend requires the psycopg dependency") from exc
            return _PostgresConnection(psycopg.connect(self.dsn, row_factory=dict_row))

        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def initialize(self) -> None:
        if self.backend == "postgresql":
            self._initialize_postgresql()
            return
        with closing(self.connect()) as connection:
            schema_version = connection.execute("PRAGMA user_version").fetchone()[0]
            if schema_version < 1:
                connection.execute("DROP INDEX IF EXISTS idx_articles_hash")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS companies (
                    company_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    company_type TEXT NOT NULL,
                    region TEXT,
                    competitor_bucket TEXT,
                    headquarters TEXT,
                    employee_count INTEGER,
                    main_website TEXT,
                    updates_website TEXT,
                    data_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS company_offerings (
                    offering_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_id TEXT NOT NULL,
                    segment TEXT NOT NULL,
                    capability TEXT,
                    FOREIGN KEY(company_id) REFERENCES companies(company_id)
                );

                CREATE TABLE IF NOT EXISTS articles (
                    article_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'en',
                    content_hash TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    region TEXT,
                    competitor_bucket TEXT,
                    segment TEXT,
                    article_category TEXT,
                    impact_score INTEGER,
                    impact_label TEXT,
                    relevance_score REAL,
                    confidence REAL,
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    source_date TEXT,
                    fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS article_sources (
                    article_id TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    provider TEXT,
                    published_at TEXT,
                    fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(article_id, source_url),
                    FOREIGN KEY(article_id) REFERENCES articles(article_id)
                );

                CREATE TABLE IF NOT EXISTS article_duplicates (
                    duplicate_article_id TEXT NOT NULL,
                    canonical_article_id TEXT NOT NULL,
                    similarity_score REAL NOT NULL,
                    decision TEXT NOT NULL,
                    detected_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(duplicate_article_id, canonical_article_id),
                    FOREIGN KEY(duplicate_article_id) REFERENCES articles(article_id),
                    FOREIGN KEY(canonical_article_id) REFERENCES articles(article_id)
                );

                CREATE TABLE IF NOT EXISTS duplicate_observations (
                    observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    canonical_article_id TEXT NOT NULL,
                    candidate_content_hash TEXT NOT NULL,
                    candidate_url TEXT NOT NULL,
                    similarity_score REAL NOT NULL,
                    decision TEXT NOT NULL,
                    observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(canonical_article_id, candidate_content_hash, candidate_url),
                    FOREIGN KEY(canonical_article_id) REFERENCES articles(article_id)
                );

                CREATE TABLE IF NOT EXISTS domain_request_slots (
                    host TEXT PRIMARY KEY,
                    next_allowed_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vector_embeddings (
                    subject_type TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    dimensions INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(subject_type, subject_id)
                );

                CREATE TABLE IF NOT EXISTS review_items (
                    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    article_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    reviewer TEXT,
                    reviewer_notes TEXT,
                    requested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    resolved_at TEXT,
                    FOREIGN KEY(article_id) REFERENCES articles(article_id)
                );

                CREATE TABLE IF NOT EXISTS fetch_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    fetched_count INTEGER NOT NULL DEFAULT 0,
                    discarded_count INTEGER NOT NULL DEFAULT 0,
                    duplicate_count INTEGER NOT NULL DEFAULT 0,
                    review_count INTEGER NOT NULL DEFAULT 0,
                    stored_count INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    status TEXT NOT NULL DEFAULT 'running'
                );

                CREATE TABLE IF NOT EXISTS fetch_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    level TEXT NOT NULL,
                    event TEXT NOT NULL,
                    message TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(run_id) REFERENCES fetch_runs(run_id)
                );

                CREATE INDEX IF NOT EXISTS idx_articles_company ON articles(company_name);
                CREATE INDEX IF NOT EXISTS idx_articles_category ON articles(article_category);
                CREATE INDEX IF NOT EXISTS idx_articles_impact ON articles(impact_score);
                CREATE INDEX IF NOT EXISTS idx_articles_review ON articles(review_status);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_articles_company_hash
                    ON articles(company_name, content_hash);
                CREATE INDEX IF NOT EXISTS idx_fetch_logs_event ON fetch_logs(event);
                """
            )
            connection.execute("PRAGMA user_version = 1")
            connection.commit()

    def _initialize_postgresql(self) -> None:
        migration_directory = Path(__file__).resolve().parents[2] / "migrations" / "postgresql"
        with closing(self.connect()) as connection:
            connection.execute("SELECT pg_advisory_xact_lock(706146379)")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
            row = connection.execute("SELECT MAX(version) AS version FROM schema_migrations").fetchone()
            version = row["version"] if row and row["version"] is not None else 0
            for migration_file in sorted(migration_directory.glob("*.sql")):
                stem_parts = migration_file.stem.split("_", 1)
                try:
                    migration_version = int(stem_parts[0])
                except (ValueError, IndexError):
                    continue
                if migration_version <= version:
                    continue
                for statement in migration_file.read_text(encoding="utf-8").split(";"):
                    if statement.strip():
                        connection.execute(statement)
                connection.execute(
                    "INSERT INTO schema_migrations(version) VALUES (?)",
                    (migration_version,),
                )
                version = migration_version

            connection.commit()

    def migrate_sqlite_data(self, source_path: str | Path) -> dict[str, int]:
        """Copy the current SQLite v1 data into an empty PostgreSQL database once."""
        if self.backend != "postgresql":
            raise ValueError("SQLite data migration requires the PostgreSQL backend")

        source = Path(source_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"SQLite source database does not exist: {source}")

        tables = (
            "companies",
            "company_offerings",
            "articles",
            "article_sources",
            "article_duplicates",
            "duplicate_observations",
            "vector_embeddings",
            "review_items",
            "fetch_runs",
            "fetch_logs",
        )
        sqlite_connection = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
        sqlite_connection.row_factory = sqlite3.Row
        try:
            source_tables = {
                row["name"] for row in sqlite_connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            missing_tables = set(tables) - source_tables
            if missing_tables:
                raise ValueError(f"SQLite source is missing tables: {', '.join(sorted(missing_tables))}")

            counts = {
                table: sqlite_connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in tables
            }
            with closing(self.connect()) as connection:
                target_counts = {
                    table: connection.execute(f"SELECT COUNT(*) AS row_count FROM {table}").fetchone()["row_count"]
                    for table in tables
                }
                nonempty = [table for table, count in target_counts.items() if count]
                if nonempty:
                    raise ValueError(
                        "Refusing to merge into non-empty PostgreSQL tables: " + ", ".join(nonempty)
                    )

                for table in tables:
                    cursor = sqlite_connection.execute(f"SELECT * FROM {table}")
                    column_names = [description[0] for description in cursor.description]
                    columns = ", ".join(column_names)
                    placeholders = ", ".join("?" for _ in column_names)
                    insert_sql = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
                    for row in cursor:
                        connection.execute(insert_sql, tuple(row[column] for column in column_names))

                for table, column in (
                    ("company_offerings", "offering_id"),
                    ("duplicate_observations", "observation_id"),
                    ("review_items", "review_id"),
                    ("fetch_runs", "run_id"),
                    ("fetch_logs", "log_id"),
                ):
                    connection.execute(
                        f"""SELECT setval(
                            pg_get_serial_sequence('{table}', '{column}'),
                            COALESCE(MAX({column}), 1), MAX({column}) IS NOT NULL
                        ) FROM {table}"""
                    )
                connection.commit()
            return counts
        finally:
            sqlite_connection.close()

    def start_fetch_run(self, company_name: str, provider: str = "mixed") -> int:
        started_at = datetime.now(UTC).isoformat()
        with closing(self.connect()) as connection:
            cursor = connection.execute(
                "INSERT INTO fetch_runs(company_name, provider, started_at) VALUES (?, ?, ?) RETURNING run_id",
                (company_name, provider, started_at),
            )
            run_id = cursor.fetchone()["run_id"]
            connection.commit()
            return int(run_id)

    def upsert_company(self, company_id: str, name: str, company_type: str, data: dict,
                       offerings: list[dict], region: str | None = None,
                       competitor_bucket: str | None = None, headquarters: str | None = None,
                       employee_count: int | None = None, main_website: str | None = None,
                       updates_website: str | None = None) -> None:
        with closing(self.connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            timestamp_expression = "CURRENT_TIMESTAMP::text" if self.backend == "postgresql" else "CURRENT_TIMESTAMP"
            data_to_store = dict(data)
            existing = connection.execute(
                "SELECT data_json FROM companies WHERE company_id = ?", (company_id,)
            ).fetchone()
            if existing:
                try:
                    previous_data = json.loads(existing["data_json"])
                except (TypeError, json.JSONDecodeError):
                    previous_data = {}
                if "_discovery_state" in previous_data:
                    data_to_store["_discovery_state"] = previous_data["_discovery_state"]
            connection.execute(
                f"""
                INSERT INTO companies(company_id, name, company_type, region, competitor_bucket,
                    headquarters, employee_count, main_website, updates_website, data_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(company_id) DO UPDATE SET name=excluded.name, company_type=excluded.company_type,
                    region=excluded.region, competitor_bucket=excluded.competitor_bucket,
                    headquarters=excluded.headquarters, employee_count=excluded.employee_count,
                    main_website=excluded.main_website, updates_website=excluded.updates_website,
                    data_json=excluded.data_json, updated_at={timestamp_expression}
                """,
                (company_id, name, company_type, region, competitor_bucket, headquarters,
                 employee_count, main_website, updates_website, json.dumps(data_to_store, ensure_ascii=False)),
            )
            connection.execute("DELETE FROM company_offerings WHERE company_id = ?", (company_id,))
            for offering in offerings:
                segment = offering.get("segment") or ""
                for capability in offering.get("capabilities", []) or [None]:
                    connection.execute(
                        "INSERT INTO company_offerings(company_id, segment, capability) VALUES (?, ?, ?)",
                        (company_id, segment, capability),
                    )
            connection.commit()

    def get_discovery_source_state(self, company_id: str, source_url: str) -> dict:
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT data_json FROM companies WHERE company_id = ?", (company_id,)
            ).fetchone()
        if not row:
            return {}
        try:
            payload = json.loads(row["data_json"])
        except (TypeError, json.JSONDecodeError):
            return {}
        return payload.get("_discovery_state", {}).get("sources", {}).get(source_url, {})

    def save_discovery_source_state(self, company_id: str, source_url: str, state: dict) -> None:
        self._update_discovery_state(company_id, "sources", source_url, state)

    def get_candidate_state(self, company_id: str, candidate_url: str) -> dict:
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT data_json FROM companies WHERE company_id = ?", (company_id,)
            ).fetchone()
        if not row:
            return {}
        try:
            payload = json.loads(row["data_json"])
        except (TypeError, json.JSONDecodeError):
            return {}
        return payload.get("_discovery_state", {}).get("candidates", {}).get(candidate_url, {})

    def save_candidate_state(self, company_id: str, candidate_url: str, state: dict) -> None:
        self._update_discovery_state(company_id, "candidates", candidate_url, state)

    def _update_discovery_state(self, company_id: str, collection: str,
                                key: str, state: dict) -> None:
        with closing(self.connect()) as connection:
            timestamp_expression = "CURRENT_TIMESTAMP::text" if self.backend == "postgresql" else "CURRENT_TIMESTAMP"
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT data_json FROM companies WHERE company_id = ?", (company_id,)
            ).fetchone()
            if not row:
                connection.rollback()
                return
            try:
                payload = json.loads(row["data_json"])
            except (TypeError, json.JSONDecodeError):
                payload = {}
            discovery_state = payload.setdefault("_discovery_state", {})
            entries = discovery_state.setdefault(collection, {})
            entries[key] = state
            # Keep persisted state bounded while retaining the most recently touched keys.
            if len(entries) > 5000:
                newest = sorted(
                    entries.items(),
                    key=lambda item: item[1].get("checked_at", ""),
                    reverse=True,
                )[:5000]
                discovery_state[collection] = dict(newest)
            connection.execute(
                f"UPDATE companies SET data_json = ?, updated_at = {timestamp_expression} "
                "WHERE company_id = ?",
                (json.dumps(payload, ensure_ascii=False), company_id),
            )
            connection.commit()

    def log_event(self, run_id: int | None, level: str, event: str, message: str, details: dict | None = None) -> None:
        with closing(self.connect()) as connection:
            connection.execute(
                """
                INSERT INTO fetch_logs(run_id, level, event, message, details_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, level.upper(), event, message, json.dumps(details or {}, ensure_ascii=False)),
            )
            connection.commit()

    def finish_fetch_run(self, run_id: int, counts: dict[str, int], status: str = "completed") -> None:
        with closing(self.connect()) as connection:
            connection.execute(
                """
                UPDATE fetch_runs SET fetched_count=?, discarded_count=?, duplicate_count=?,
                    review_count=?, stored_count=?, completed_at=?, status=? WHERE run_id=?
                """,
                (
                    counts.get("fetched", 0), counts.get("discarded", 0),
                    counts.get("duplicates", 0), counts.get("review", 0),
                    counts.get("stored", 0), datetime.now(UTC).isoformat(), status, run_id,
                ),
            )
            connection.commit()

    def find_article_by_hash(self, content_hash: str, company_name: str):
        with closing(self.connect()) as connection:
            return connection.execute(
                "SELECT article_id FROM articles WHERE content_hash = ? AND company_name = ? LIMIT 1",
                (content_hash, company_name),
            ).fetchone()

    def insert_article(self, article, content_hash: str, relevance_score: float, provider: str,
                       source_url: str, vector, dimensions: int, model_name: str,
                       vector_subject_type: str) -> str | None:
        metadata = article.metadata.model_dump(mode="json")
        metadata["content_blocks"] = [block.model_dump(mode="json") for block in article.content_blocks]
        with closing(self.connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            canonical = connection.execute(
                "SELECT article_id FROM articles WHERE company_name = ? AND content_hash = ? LIMIT 1",
                (article.metadata.company_name, content_hash),
            ).fetchone()
            if canonical:
                connection.rollback()
                return canonical["article_id"]
            inserted = connection.execute(
                """
                INSERT INTO articles(
                    article_id, title, normalized_text, language, content_hash,
                    company_name, region, competitor_bucket, segment, article_category,
                    impact_score, impact_label, relevance_score, confidence, review_status,
                    source_date, fetched_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(company_name, content_hash) DO NOTHING
                RETURNING article_id
                """,
                (
                    article.article_id, article.title, article.normalized_text, article.language,
                    content_hash, article.metadata.company_name, article.metadata.region,
                    article.metadata.competitor_bucket.value, article.metadata.segment,
                    article.metadata.article_category.value, article.metadata.impact_score,
                    article.metadata.impact_label, relevance_score, article.metadata.confidence,
                    article.metadata.review_status.value,
                    article.metadata.source_date.isoformat() if article.metadata.source_date else None,
                    article.metadata.fetched_at.isoformat(), json.dumps(metadata, ensure_ascii=False),
                ),
            ).fetchone()
            if not inserted:
                canonical = connection.execute(
                    "SELECT article_id FROM articles WHERE company_name = ? AND content_hash = ? LIMIT 1",
                    (article.metadata.company_name, content_hash),
                ).fetchone()
                connection.commit()
                return canonical["article_id"] if canonical else None
            vector_text = "[" + ",".join(format(float(item), ".9g") for item in np.asarray(vector, dtype=np.float32).reshape(-1)) + "]"
            connection.execute(
                """
                INSERT INTO vector_embeddings(subject_type, subject_id, vector, embedding, dimensions, model_name)
                VALUES (?, ?, ?, ?::vector, ?, ?)
                """,
                (vector_subject_type, article.article_id, np.asarray(vector, dtype=np.float32).tobytes(),
                 vector_text, dimensions, model_name),
            )
            source_urls = {str(url) for url in article.metadata.source_urls}
            source_urls.add(source_url)
            for url in source_urls:
                connection.execute(
                    """
                    INSERT INTO article_sources(article_id, source_url, provider, published_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT DO NOTHING
                    """,
                    (article.article_id, url, provider,
                     article.metadata.source_date.isoformat() if article.metadata.source_date else None),
                )
            connection.commit()

    def attach_duplicate_source(self, canonical_id: str, candidate_hash: str, source_url: str,
                                provider: str, similarity: float, decision: str) -> None:
        with closing(self.connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT INTO article_sources(article_id, source_url, provider) VALUES (?, ?, ?) "
                "ON CONFLICT DO NOTHING",
                (canonical_id, source_url, provider),
            )
            connection.execute(
                """
                INSERT INTO duplicate_observations(
                    canonical_article_id, candidate_content_hash, candidate_url, similarity_score, decision
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT DO NOTHING
                """,
                (canonical_id, candidate_hash, source_url, similarity, decision),
            )
            connection.commit()
            return None

    def add_duplicate_review(self, candidate_id: str, canonical_id: str, score: float, reason: str) -> None:
        with closing(self.connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO article_duplicates(
                    duplicate_article_id, canonical_article_id, similarity_score, decision
                ) VALUES (?, ?, ?, 'review')
                ON CONFLICT DO NOTHING
                """,
                (candidate_id, canonical_id, score),
            )
            connection.execute(
                "INSERT INTO review_items(article_id, reason) VALUES (?, ?)",
                (candidate_id, reason),
            )
            connection.commit()

    def resolve_review(self, article_id: str, decision: str, reviewer: str, notes: str = "") -> None:
        if decision not in {"approved", "rejected"}:
            raise ValueError("Review decision must be 'approved' or 'rejected'")
        reviewer = reviewer.strip()
        if not reviewer:
            raise ValueError("Reviewer name cannot be blank")
        with closing(self.connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            updated = connection.execute(
                "UPDATE articles SET review_status = ? WHERE article_id = ? AND review_status = 'pending'",
                (decision, article_id),
            )
            if updated.rowcount == 0:
                connection.rollback()
                raise ValueError(f"Article not found or not pending review: {article_id}")
            connection.execute(
                """
                UPDATE review_items SET status=?, reviewer=?, reviewer_notes=?, resolved_at=?
                WHERE article_id=? AND status='pending'
                """,
                (decision, reviewer, notes, datetime.now(UTC).isoformat(), article_id),
            )
            connection.execute(
                """
                INSERT INTO fetch_logs(level, event, message, details_json)
                VALUES ('INFO', 'human_review_resolved', 'Human review decision recorded', ?)
                """,
                (json.dumps({"article_id": article_id, "decision": decision,
                             "reviewer": reviewer, "notes": notes}, ensure_ascii=False),),
            )
            connection.commit()

    def wait_for_domain_slot(self, host: str, requests_per_minute: int,
                             minimum_interval_seconds: float = 0.0) -> None:
        """Reserve a per-host request slot atomically across processes."""
        interval = max(60.0 / requests_per_minute, minimum_interval_seconds)
        now = time.time()
        with closing(self.connect()) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS domain_request_slots "
                "(host TEXT PRIMARY KEY, next_allowed_at REAL NOT NULL)"
            )
            if self.backend == "postgresql":
                row = connection.execute(
                    """
                    INSERT INTO domain_request_slots(host, next_allowed_at)
                    VALUES (?, ?)
                    ON CONFLICT(host) DO UPDATE SET
                        next_allowed_at = GREATEST(domain_request_slots.next_allowed_at, ?) + ?
                    RETURNING next_allowed_at - ? AS reserved_slot
                    """,
                    (host, now + interval, now, interval, interval),
                ).fetchone()
                slot = float(row["reserved_slot"])
                connection.commit()
                delay = slot - now
                if delay > 0:
                    time.sleep(delay)
                return

            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT next_allowed_at FROM domain_request_slots WHERE host = ?",
                (host,),
            ).fetchone()
            slot = max(now, row["next_allowed_at"] if row else now)
            connection.execute(
                """
                INSERT INTO domain_request_slots(host, next_allowed_at)
                VALUES (?, ?)
                ON CONFLICT(host) DO UPDATE SET next_allowed_at = excluded.next_allowed_at
                """,
                (host, slot + interval),
            )
            connection.commit()
        delay = slot - now
        if delay > 0:
            time.sleep(delay)

    def get_recent_article_texts(self, company_name: str, limit: int = 1000) -> list[dict]:
        with closing(self.connect()) as connection:
            rows = connection.execute(
                """
                SELECT article_id, content_hash, normalized_text
                FROM articles
                WHERE company_name = ?
                ORDER BY fetched_at DESC
                LIMIT ?
                """,
                (company_name, max(1, min(limit, 5000))),
            ).fetchall()
            return [dict(row) for row in rows]
