import os
import unittest
from pathlib import Path
from unittest.mock import patch

from pythonproject.config import SETTINGS
from pythonproject.database import Database, _PostgresConnection


class FakeConnection:
    def __init__(self):
        self.query = None
        self.parameters = None

    def execute(self, query, parameters):
        self.query = query
        self.parameters = parameters
        return "cursor"


class PostgresBackendTests(unittest.TestCase):
    def test_postgres_connection_translates_sqlite_placeholders_and_begin(self):
        raw_connection = FakeConnection()
        connection = _PostgresConnection(raw_connection)

        result = connection.execute("BEGIN IMMEDIATE")
        self.assertEqual(raw_connection.query, "BEGIN")
        self.assertEqual(raw_connection.parameters, ())
        self.assertEqual(result, "cursor")

        connection.execute("SELECT * FROM articles WHERE company_name = ?", ("Aranca",))
        self.assertEqual(raw_connection.query, "SELECT * FROM articles WHERE company_name = %s")
        self.assertEqual(raw_connection.parameters, ("Aranca",))

    def test_postgres_settings_fail_clearly_without_dsn_environment_variable(self):
        variable_name = SETTINGS.database.postgres_dsn_env
        with patch.dict(os.environ, {variable_name: ""}):
            with self.assertRaisesRegex(RuntimeError, variable_name):
                Database.from_settings()

    def test_postgres_initial_migration_exists_and_contains_core_tables(self):
        migration = (
            Path(__file__).parents[1]
            / "migrations"
            / "postgresql"
            / "001_initial_schema.sql"
        )
        sql = migration.read_text(encoding="utf-8").casefold()
        for table_name in (
            "companies",
            "company_offerings",
            "articles",
            "article_sources",
            "article_duplicates",
            "duplicate_observations",
            "domain_request_slots",
            "vector_embeddings",
            "review_items",
            "fetch_runs",
            "fetch_logs",
        ):
            with self.subTest(table=table_name):
                self.assertIn(f"create table {table_name}", sql)


if __name__ == "__main__":
    unittest.main()
