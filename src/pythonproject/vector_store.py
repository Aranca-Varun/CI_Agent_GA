import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from .database import Database


class SQLiteVectorStore:
    """Testing vector store backed by SQLite; migrate the interface to pgvector later."""

    def __init__(self, db_path: str | Path, dimensions: int, model_name: str):
        self.db_path = Path(db_path)
        self.dimensions = dimensions
        self.model_name = model_name
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_embeddings (
                    subject_type TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    dimensions INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (subject_type, subject_id)
                )
                """
            )
            connection.commit()

    def upsert(self, subject_type: str, subject_id: str, vector: np.ndarray) -> None:
        value = np.asarray(vector, dtype=np.float32).reshape(-1)
        if value.size != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, got {value.size}")
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO vector_embeddings
                    (subject_type, subject_id, vector, dimensions, model_name)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(subject_type, subject_id) DO UPDATE SET
                    vector=excluded.vector,
                    dimensions=excluded.dimensions,
                    model_name=excluded.model_name,
                    created_at=CURRENT_TIMESTAMP
                """,
                (subject_type, subject_id, value.tobytes(), self.dimensions, self.model_name),
            )
            connection.commit()

    def search(self, subject_type: str, query: np.ndarray, limit: int = 10) -> list[dict]:
        query_vector = np.asarray(query, dtype=np.float32).reshape(-1)
        if query_vector.size != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, got {query_vector.size}")

        matches = []
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT subject_id, vector, model_name
                FROM vector_embeddings
                WHERE subject_type = ? AND model_name = ? AND dimensions = ?
                """,
                (subject_type, self.model_name, self.dimensions),
            ).fetchall()

        for row in rows:
            candidate = np.frombuffer(row["vector"], dtype=np.float32)
            query_norm = float(np.linalg.norm(query_vector))
            candidate_norm = float(np.linalg.norm(candidate))
            score = 0.0
            if query_norm and candidate_norm:
                score = float(np.dot(query_vector, candidate) / (query_norm * candidate_norm))
            matches.append({"subject_id": row["subject_id"], "score": score})

        matches.sort(key=lambda item: item["score"], reverse=True)
        return matches[:limit]


class PostgresVectorStore:
    """PostgreSQL-backed float32 vectors; similarity remains an explicit Python scan."""

    def __init__(self, database: Database, dimensions: int, model_name: str):
        self.database = database
        self.dimensions = dimensions
        self.model_name = model_name

    def upsert(self, subject_type: str, subject_id: str, vector: np.ndarray) -> None:
        value = np.asarray(vector, dtype=np.float32).reshape(-1)
        if value.size != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, got {value.size}")
        vector_text = "[" + ",".join(format(float(item), ".9g") for item in value) + "]"
        with closing(self.database.connect()) as connection:
            connection.execute(
                """
                INSERT INTO vector_embeddings
                    (subject_type, subject_id, vector, embedding, dimensions, model_name)
                VALUES (?, ?, ?, ?::vector, ?, ?)
                ON CONFLICT(subject_type, subject_id) DO UPDATE SET
                    vector=excluded.vector,
                    embedding=excluded.embedding,
                    dimensions=excluded.dimensions,
                    model_name=excluded.model_name,
                    created_at=CURRENT_TIMESTAMP
                """,
                (subject_type, subject_id, value.tobytes(), vector_text,
                 self.dimensions, self.model_name),
            )
            connection.commit()

    def search(self, subject_type: str, query: np.ndarray, limit: int = 10) -> list[dict]:
        query_vector = np.asarray(query, dtype=np.float32).reshape(-1)
        if query_vector.size != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, got {query_vector.size}")
        vector_text = "[" + ",".join(format(float(item), ".9g") for item in query_vector) + "]"
        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """
                SELECT subject_id,
                       1 - (embedding <=> ?::vector) AS score
                FROM vector_embeddings
                WHERE subject_type = ?
                  AND model_name = ?
                  AND dimensions = ?
                  AND embedding IS NOT NULL
                ORDER BY embedding <=> ?::vector
                LIMIT ?
                """,
                (vector_text, subject_type, self.model_name,
                 self.dimensions, vector_text, max(1, limit)),
            ).fetchall()
        return [{"subject_id": str(row["subject_id"]), "score": float(row["score"])}
                for row in rows]


def create_vector_store(database: Database, dimensions: int, model_name: str):
    if database.backend == "sqlite":
        return SQLiteVectorStore(database.path, dimensions, model_name)
    return PostgresVectorStore(database, dimensions, model_name)