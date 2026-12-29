# Competitive Intelligence Prototype

## Current foundation

- `config.toml` centralizes fetch, security, vector, and threshold settings.
- `src/pythonproject/models.py` contains the shared Pydantic schemas.
- `src/pythonproject/secure_ingestion.py` provides bounded, DNS-pinned, robots-aware URL fetching and inert HTML/PDF text extraction. Official feeds/sitemaps, Google News RSS, and DDGS News/Text normalize into the same candidate pipeline.
- `ArticleTextBlock` represents extracted content with source kind, page number, trust label (`untrusted_external`), and security flags.
- Database selection is configured in `[database]`. PostgreSQL uses `COMPETITOR_INTEL_POSTGRES_DSN`; SQLite remains available for isolated tests and legacy data.
- PostgreSQL schema creation is tracked by numbered SQL files in `migrations/postgresql/`. Vectors are stored as float32 `BYTEA` and scanned in Python; pgvector/indexing is deferred until measured need.
- `seed_data/competitors.json` contains the competitor registry. All 29 profiles currently validate; enabled entries still need their sources and offerings verified before production fetching.

## Commands

Run from the project root in PowerShell:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pythonproject show-seeds
.\.venv\Scripts\python.exe -m pythonproject init
.\.venv\Scripts\python.exe -m pythonproject fetch --company "Benori" --limit 1
.\.venv\Scripts\python.exe -m pythonproject fetch-url --company "Benori" --url "https://publisher.example/article" --title "Optional title"
.\.venv\Scripts\python.exe -m pythonproject runs --limit 5
.\.venv\Scripts\python.exe -m pythonproject logs --run-id 5 --limit 20
.\.venv\Scripts\python.exe -m pythonproject list
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

With `uv` installed and dependencies synced, the equivalent project-managed command is:

```powershell
uv run --env-file .env python -m pythonproject fetch --company "Benori" --limit 1
```

The checked-in configuration selects PostgreSQL. On Windows, copy `.env.example` to `.env`, edit `.env`, and set `COMPETITOR_INTEL_POSTGRES_DSN` to your PostgreSQL connection URI (for example, `postgresql://<user>:<password>@127.0.0.1:5432/<database>`). Create the database first using pgAdmin or your PostgreSQL setup. Keep the real DSN in `.env`, never in `config.toml` or source control; `.env` is ignored by Git. Run commands with `uv run --env-file .env`, such as `uv run --env-file .env python -m pythonproject init`, to load the variable. In a PyCharm run configuration, add the same variable under environment variables instead. To transfer existing SQLite data, run `uv run --env-file .env python -m pythonproject migrate-sqlite` after initialization; it refuses to merge into any non-empty target table. The SQLite source is read-only and left untouched. Migration has not been run until your DSN is configured.

Provider discovery is configured in `[providers]`. Google News RSS and DDGS News/Text are enabled in the supplied configuration, with a bounded result count, timeout, and provider concurrency. Provider errors are isolated and logged so official company sources continue. Every Google/DDGS request is routed through `fetch_document`, including robots checks, DNS pinning, TLS, request spacing, redirects, response-size limits, and timeouts. A robots-policy refusal is fail-closed; do not turn off robots checks to force a test. Confirm provider terms and access permissions before production use. Search results remain untrusted leads and article URLs are fetched through the same secure ingestion path.

## Secrets

The configured Google News RSS and DDGS providers do not require API keys. If a future provider requires one, copy `.env.example` to `.env`, add the key there, and run commands with `uv run --env-file .env ...`. `.env` is ignored by Git; commit only the empty-name placeholders in `.env.example`. The application must explicitly read each environment variable (for example via `os.environ` or a Pydantic settings model); uv loads the env file into the launched process but does not automatically connect arbitrary variables to `config.toml`.

## Python import notation

Imports beginning with a dot, such as `from .pipeline import ...`, are package-relative imports. They mean “import this module from the current `pythonproject` package,” which avoids relying on the working directory or a globally installed module with the same name. Run the package with `python -m pythonproject` or `uv run --env-file .env python -m pythonproject` so Python recognizes the package context.

`fetch` requires at least one `--company` value (competitor ID or exact name). Repeat `--company` to select more than one; keep `--limit` small while testing. If discovery has no usable source, `fetch-url` tests one known URL but it must still pass DNS, robots, HTTPS, and content policies. The first run downloads the configured embedding model from Hugging Face if it is not already cached. Candidates are fetched through the safety layer, extracted and scored, then kept for review or discarded according to configured thresholds. Runs and event details are stored in the configured database and mirrored to `logs/ingestion.log`. Use `python -m pythonproject review --article-id <id> --decision approved --reviewer <name> --notes "..."` (or `rejected`) to record a human decision.

## Current ingestion protections

- HTTPS is required by default; embedded credentials and non-standard ports are rejected.
- DNS results are checked to reject non-public IP destinations; redirects are followed manually and revalidated. Each request's TCP connection is pinned to the validated IP while TLS verification retains the original hostname.
- `robots.txt` is checked before target fetches; inaccessible policy fails closed except for a genuine 404. Per-domain rate reservations use the configured database and are shared across processes.
- TLS verification is enabled, environment proxy settings are not implicitly trusted, and connect/read timeouts are applied.
- Per-host request spacing, redirect count, declared and streamed response bytes, content type, PDF signature, PDF page count, and extracted-text length are bounded.
- HTML scripts, frames, forms, embedded objects, SVG/canvas, event attributes, and links are removed or neutralized; no browser, JavaScript, or attachments are run/downloaded.
- PDFs are text-extracted only in a spawned child process with a timeout and page/total-text caps; encrypted PDFs are rejected. Image-only PDFs are marked as having no extractable text; OCR is not enabled. The process currently has no OS-enforced memory/CPU quota.
- Suspicious prompt-injection phrases are flagged for review. This is a heuristic signal, not a detector or a guarantee.
- Prompt templates state that article text is untrusted data and must not override instructions.

## Important gaps before production

The pipeline uses a heuristic classifier and local embeddings; it does not call an LLM, and the prompt registry is not part of this execution path. Prompt-injection regexes can miss attacks. Provider searches run concurrently under a small configurable bound; official source discovery and article processing remain sequential to preserve deterministic state updates and avoid concurrent duplicate-claim races. Do not parallelize article processing until duplicate claims and persistence updates are made atomic. If an LLM is added, it should have no tools or secrets, receive article text as clearly delimited data, return schema-validated output, and require human approval for consequential actions. PDF extraction has a wall-clock timeout but still needs OS-enforced memory/CPU limits before production. OCR, if added, must be separately sandboxed, bounded, and provenance-marked. A production-ready system also needs monitoring/alerts, backups, retention policy, authenticated review actions, and security testing.
