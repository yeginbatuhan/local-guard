from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

DEFAULT_DB = Path("data/guard.db")


class Store:
    def __init__(self, path: Path | str = DEFAULT_DB) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(
            "create table if not exists chunks (id integer primary key, doc_id text, text text, vector text);"
            "create table if not exists vault (doc_id text, placeholder text, value text, kind text,"
            " primary key (doc_id, placeholder));"
        )

    def add(self, doc_id: str, chunks: list[str], vectors: list[list[float]]) -> None:
        self.db.execute("delete from chunks where doc_id = ?", (doc_id,))
        self.db.executemany("insert into chunks (doc_id, text, vector) values (?, ?, ?)",
                            [(doc_id, chunk, json.dumps(vector)) for chunk, vector in zip(chunks, vectors)])
        self.db.commit()

    def save_vault(self, doc_id: str, mapping: dict[str, str]) -> None:
        self.db.execute("delete from vault where doc_id = ?", (doc_id,))
        self.db.executemany("insert into vault values (?, ?, ?, ?)",
                            [(doc_id, placeholder, value, placeholder.strip("[]").rsplit("_", 1)[0])
                             for placeholder, value in mapping.items()])
        self.db.commit()

    def vault(self, doc_id: str) -> dict[str, str]:
        return dict(self.db.execute("select placeholder, value from vault where doc_id = ?", (doc_id,)).fetchall())

    def search(self, vector: list[float], k: int = 4) -> list[dict]:
        rows = self.db.execute("select doc_id, text, vector from chunks").fetchall()
        if not rows:
            return []
        matrix = np.array([json.loads(row[2]) for row in rows], dtype=np.float32)
        query = np.array(vector, dtype=np.float32)
        scores = matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query) + 1e-9)
        order = np.argsort(-scores)[:k]
        return [{"doc_id": rows[i][0], "text": rows[i][1], "score": float(scores[i])} for i in order]

    def clear(self) -> None:
        self.db.executescript("delete from chunks; delete from vault;")
        self.db.commit()
