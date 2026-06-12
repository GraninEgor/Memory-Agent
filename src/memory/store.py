import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
import numpy as np
from src.config import settings
from src.logger import logger


class MemoryStore:
    def __init__(self):
        chroma_path = Path(settings.chromadb_path)
        chroma_path.mkdir(parents=True, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(
            path=str(chroma_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="user_memories",
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = SentenceTransformer(settings.embedding_model)
        sqlite_path = Path(settings.sqlite_path)
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(sqlite_path), check_same_thread=False)
        self._init_sqlite()

    def _init_sqlite(self):
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS goals (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                deadline TEXT,
                status TEXT DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS preferences (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                category TEXT DEFAULT 'general',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS do_not_probe (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS patterns (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS interactions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                persona TEXT NOT NULL,
                user_message TEXT NOT NULL,
                assistant_message TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_goals_user ON goals(user_id);
            CREATE INDEX IF NOT EXISTS idx_preferences_user ON preferences(user_id);
            CREATE INDEX IF NOT EXISTS idx_do_not_probe_user ON do_not_probe(user_id);
            CREATE INDEX IF NOT EXISTS idx_interactions_user ON interactions(user_id);
        """)
        self.db.commit()

    def _embed(self, text: str) -> list[float]:
        return self.embedder.encode(text).tolist()

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def store_memory(
        self,
        user_id: str,
        text: str,
        memory_type: str = "fact",
        importance: int = 5,
        category: str = "general",
        do_not_probe: bool = False,
        source_interaction_id: Optional[str] = None,
    ) -> str:
        mem_id = str(uuid.uuid4())
        created_at = self._now()
        embedding = self._embed(text)
        metadata = {
            "user_id": user_id,
            "type": memory_type,
            "importance": str(importance),
            "category": category,
            "do_not_probe": str(do_not_probe),
            "created_at": created_at,
            "source_interaction_id": source_interaction_id or "",
        }
        self.collection.add(
            ids=[mem_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[metadata],
        )
        self._store_structured(user_id, mem_id, memory_type, text, importance, category, do_not_probe, created_at)
        logger.info(f"Memory stored | user={user_id} type={memory_type} id={mem_id[:8]} importance={importance}")
        return mem_id

    def _store_structured(self, user_id: str, mem_id: str, memory_type: str, text: str, importance: int, category: str, do_not_probe: bool, created_at: str):
        cursor = self.db.cursor()
        if memory_type == "goal":
            cursor.execute(
                "INSERT OR REPLACE INTO goals (id, user_id, content, deadline, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (mem_id, user_id, text, "", "active", created_at, created_at),
            )
        elif memory_type == "preference":
            cursor.execute(
                "INSERT OR REPLACE INTO preferences (id, user_id, content, category, created_at) VALUES (?, ?, ?, ?, ?)",
                (mem_id, user_id, text, category, created_at),
            )
        elif memory_type == "do_not_probe":
            cursor.execute(
                "INSERT OR REPLACE INTO do_not_probe (id, user_id, content, created_at) VALUES (?, ?, ?, ?)",
                (mem_id, user_id, text, created_at),
            )
        elif memory_type == "pattern":
            cursor.execute(
                "INSERT OR REPLACE INTO patterns (id, user_id, content, created_at) VALUES (?, ?, ?, ?)",
                (mem_id, user_id, text, created_at),
            )
        self.db.commit()

    def retrieve_memories(self, user_id: str, query: str, top_k: int = None) -> list[dict]:
        if top_k is None:
            top_k = settings.retrieval_top_k
        query_embedding = self._embed(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k * 2,
            where={"user_id": user_id},
        )
        memories = []
        if results["ids"]:
            for i in range(len(results["ids"][0])):
                memories.append({
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i] if results.get("distances") else 0.0,
                })
        memories.sort(key=lambda m: int(m["metadata"].get("importance", "0")), reverse=True)
        return memories[:top_k]

    def get_goals(self, user_id: str) -> list[dict]:
        cursor = self.db.cursor()
        cursor.execute(
            "SELECT id, content, deadline, status, created_at FROM goals WHERE user_id = ? AND status = 'active' ORDER BY created_at DESC",
            (user_id,),
        )
        rows = cursor.fetchall()
        return [{"id": r[0], "content": r[1], "deadline": r[2], "status": r[3], "created_at": r[4]} for r in rows]

    def get_do_not_probe(self, user_id: str) -> list[str]:
        cursor = self.db.cursor()
        cursor.execute("SELECT content FROM do_not_probe WHERE user_id = ?", (user_id,))
        return [r[0] for r in cursor.fetchall()]

    def get_preferences(self, user_id: str) -> list[dict]:
        cursor = self.db.cursor()
        cursor.execute(
            "SELECT id, content, category, created_at FROM preferences WHERE user_id = ? ORDER BY created_at DESC",
            (user_id,),
        )
        rows = cursor.fetchall()
        return [{"id": r[0], "content": r[1], "category": r[2], "created_at": r[3]} for r in rows]

    def store_interaction(self, user_id: str, persona: str, user_message: str, assistant_message: str) -> str:
        interaction_id = str(uuid.uuid4())
        cursor = self.db.cursor()
        cursor.execute(
            "INSERT INTO interactions (id, user_id, persona, user_message, assistant_message, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            (interaction_id, user_id, persona, user_message, assistant_message, self._now()),
        )
        self.db.commit()
        return interaction_id

    def get_interaction_history(self, user_id: str, limit: int = None) -> list[dict]:
        if limit is None:
            limit = settings.max_history
        cursor = self.db.cursor()
        cursor.execute(
            "SELECT id, persona, user_message, assistant_message, timestamp FROM interactions WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?",
            (user_id, limit),
        )
        rows = cursor.fetchall()
        return [
            {"id": r[0], "persona": r[1], "user_message": r[2], "assistant_message": r[3], "timestamp": r[4]}
            for r in reversed(rows)
        ]

    def forget_by_query(self, user_id: str, query: str):
        query_embedding = self._embed(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=10,
            where={"user_id": user_id},
        )
        if results["ids"]:
            ids_to_delete = results["ids"][0]
            self.collection.delete(ids=ids_to_delete)
            cursor = self.db.cursor()
            for mem_id in ids_to_delete:
                for table in ["goals", "preferences", "do_not_probe", "patterns"]:
                    cursor.execute(f"DELETE FROM {table} WHERE id = ?", (mem_id,))
            self.db.commit()
            logger.info(f"Forget by query | user={user_id} query={query} deleted={len(ids_to_delete)}")

    def forget_all(self, user_id: str):
        self.collection.delete(where={"user_id": user_id})
        cursor = self.db.cursor()
        for table in ["goals", "preferences", "do_not_probe", "patterns", "interactions"]:
            cursor.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
        self.db.commit()
        logger.info(f"Forget all | user={user_id}")

    def close(self):
        self.db.close()
