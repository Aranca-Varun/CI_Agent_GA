import argparse
import json
from contextlib import closing
from .config import SETTINGS, project_path
from .database import Database
from .embeddings import SentenceTransformerEmbedder
from .models import CompetitorProfile, CompetitorRegistry, SeedCompanyProfile
from .vector_store import create_vector_store
def load_seed_profiles() -> tuple[dict, list]:
    seed_directory = project_path(SETTINGS.paths.seed_data_directory)
    seed_profile_path = seed_directory / "aranca_profile.json"
    with seed_profile_path.open("r", encoding="utf-8") as handle:
        raw_seed_profile = json.load(handle)
    seed_profile = SeedCompanyProfile.model_validate(raw_seed_profile).model_dump(mode="json")
    registry_path = project_path(SETTINGS.paths.competitor_registry)
    with registry_path.open("r", encoding="utf-8") as handle:
        raw_registry = json.load(handle)
    registry = CompetitorRegistry.model_validate(raw_registry)
    return seed_profile, [item.model_dump(mode="json") for item in registry.competitors]
def initialize(database: Database | None = None):
    database = database or Database.from_settings()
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
    return database, vector_store, embedder
def list_articles(database: Database) -> None:
    source_aggregation = "STRING_AGG(source_url, '; ')" if database.backend == "postgresql" else "GROUP_CONCAT(source_url, '; ')"
    with closing(database.connect()) as connection:
        rows = connection.execute(
            f"""
            SELECT article_id, title, company_name, article_category,
                   impact_score, impact_label, review_status, fetched_at,
                   (SELECT {source_aggregation} FROM article_sources
                    WHERE article_sources.article_id = articles.article_id) AS source_urls
            FROM articles
            ORDER BY fetched_at DESC
            """
        ).fetchall()
    if not rows:
        print("No articles stored yet.")
        return
    for row in rows:
        print(
            f"{row['article_id']} | {row['company_name']} | "
            f"{row['article_category']} | impact={row['impact_score']} "
            f"({row['impact_label']}) | {row['review_status']} | {row['title']} | "
            f"sources={row['source_urls'] or ''}"
        )
def main() -> None:
    parser = argparse.ArgumentParser(description="Competitive intelligence testing platform")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("init", help="Initialize the configured database and vector tables")
    migrate_parser = subparsers.add_parser(
        "migrate-sqlite", help="Copy an SQLite database into an empty PostgreSQL database"
    )
    migrate_parser.add_argument("--source", default=SETTINGS.paths.sqlite_database,
                               help="SQLite source file (defaults to configured legacy database path)")
    subparsers.add_parser("list", help="List stored articles")
    runs_parser = subparsers.add_parser("runs", help="Show recent fetch runs and counts")
    runs_parser.add_argument("--limit", type=int, default=10)
    logs_parser = subparsers.add_parser("logs", help="Show structured events for a fetch run")
    logs_parser.add_argument("--run-id", type=int, required=True)
    logs_parser.add_argument("--limit", type=int, default=100)
    review_parser = subparsers.add_parser("review", help="Approve or reject an article awaiting review")
    review_parser.add_argument("--article-id", required=True)
    review_parser.add_argument("--decision", choices=("approved", "rejected"), required=True)
    review_parser.add_argument("--reviewer", required=True)
    review_parser.add_argument("--notes", default="")
    seeds_parser = subparsers.add_parser("show-seeds", help="Validate and display seed counts")
    seeds_parser.add_argument("--details", action="store_true", help="List competitor IDs, names, and status")
    fetch_parser = subparsers.add_parser("fetch", help="Fetch and process updates for selected enabled competitors")
    fetch_parser.add_argument("--company", action="append", required=True,
                              help="Competitor ID or exact name; repeat to select multiple")
    fetch_parser.add_argument("--limit", type=int, default=3,
                              help="Maximum discovered candidate URLs per company (default: 3)")
    fetch_url_parser = subparsers.add_parser("fetch-url", help="Test one known article URL for a competitor")
    fetch_url_parser.add_argument("--company", required=True, help="Competitor ID or exact name")
    fetch_url_parser.add_argument("--url", required=True, help="Public article URL (must pass robots/security checks)")
    fetch_url_parser.add_argument("--title", default="", help="Optional article title")
    args = parser.parse_args()
    if args.command == "show-seeds":
        seed_profile, competitors = load_seed_profiles()
        print(
            f"Seed company: {seed_profile.get('firm_name')} | "
            f"offerings: {len(seed_profile.get('core_offerings', []))}"
        )
        print(f"Competitor registry records: {len(competitors)}")
        if args.details:
            for competitor in competitors:
                print(
                    f"{competitor['company_id']} | {competitor['name']} | "
                    f"enabled={competitor['enabled']} | bucket={competitor['competitor_bucket']}"
                )
        return

    if args.command in {"init", "migrate-sqlite"}:
        database, vector_store, embedder = initialize(Database.admin_from_settings())
    else:
        database, vector_store, embedder = initialize()
    if args.command == "init":
        print(f"Initialized {database.backend} and vector store")
    elif args.command == "migrate-sqlite":
        counts = database.migrate_sqlite_data(project_path(args.source))
        print(f"Copied SQLite data into PostgreSQL: {counts}")
    elif args.command == "list":
        list_articles(database)
    elif args.command == "runs":
        with closing(database.connect()) as connection:
            rows = connection.execute(
                """SELECT run_id, company_name, provider, fetched_count, discarded_count,
                          duplicate_count, review_count, stored_count, status, started_at
                   FROM fetch_runs ORDER BY run_id DESC LIMIT ?""",
                (max(1, args.limit),),
            ).fetchall()
        for row in rows:
            print(dict(row))
        if not rows:
            print("No fetch runs found.")
    elif args.command == "logs":
        with closing(database.connect()) as connection:
            rows = connection.execute(
                """SELECT created_at, level, event, message, details_json
                   FROM fetch_logs WHERE run_id = ? ORDER BY log_id LIMIT ?""",
                (args.run_id, max(1, args.limit)),
            ).fetchall()
        for row in rows:
            record = dict(row)
            record["details"] = json.loads(record.pop("details_json"))
            print(json.dumps(record, ensure_ascii=False))
        if not rows:
            print(f"No events found for run {args.run_id}.")
    elif args.command == "review":
        database.resolve_review(args.article_id, args.decision, args.reviewer, args.notes)
        print(f"Recorded {args.decision} for article {args.article_id}.")
    elif args.command == "fetch":
        if args.limit < 1:
            parser.error("--limit must be at least 1")
        seed_profile, _ = load_seed_profiles()
        from .pipeline import run_enabled_competitors

        selected = {name.casefold() for name in args.company}
        results = run_enabled_competitors(seed_profile, selected, args.limit)
        for company_name, counts in results.items():
            print(f"{company_name}: {counts}")
        if not results:
            print("No enabled competitors matched the supplied --company values.")
    elif args.command == "fetch-url":
        seed_profile, raw_competitors = load_seed_profiles()
        target = args.company.casefold()
        company = next(
            (
                CompetitorProfile.model_validate(row)
                for row in raw_competitors
                if row.get("enabled") and target in {row["company_id"].casefold(), row["name"].casefold()}
            ),
            None,
        )
        if company is None:
            parser.error("--company must identify an enabled competitor from the registry")
        from .pipeline import run_candidate_url

        counts = run_candidate_url(company, seed_profile, args.url, args.title, provider="manual")
        print(f"{company.name}: {counts}")
    else:
        parser.print_help()