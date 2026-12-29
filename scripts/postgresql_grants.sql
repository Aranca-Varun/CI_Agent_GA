-- Runtime and human-access role groups for competitive_intelligence.
-- Execute through an administrator connection after 001/002 migrations.

DO $block$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ci_app') THEN
        CREATE ROLE ci_app NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ci_reviewer') THEN
        CREATE ROLE ci_reviewer NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ci_analyst') THEN
        CREATE ROLE ci_analyst NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ci_admin') THEN
        CREATE ROLE ci_admin NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT;
    END IF;
END
$block$;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO ci_app, ci_reviewer, ci_analyst, ci_admin;

GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO ci_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO ci_app;

GRANT SELECT ON ALL TABLES IN SCHEMA public TO ci_analyst;

GRANT SELECT ON ALL TABLES IN SCHEMA public TO ci_reviewer;
GRANT UPDATE (review_status) ON TABLE articles TO ci_reviewer;
GRANT UPDATE (status, reviewer, reviewer_notes, resolved_at) ON TABLE review_items TO ci_reviewer;
GRANT INSERT, UPDATE ON TABLE article_duplicates TO ci_reviewer;

GRANT ci_app, ci_reviewer, ci_analyst TO ci_admin;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO ci_admin;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO ci_admin;

ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO ci_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO ci_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT ON TABLES TO ci_analyst, ci_reviewer;

