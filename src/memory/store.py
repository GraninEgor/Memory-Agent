import os
import warnings

os.environ["MEM0_TELEMETRY"] = "false"

from mem0 import Memory
from src.config import settings
from src.logger import logger

warnings.filterwarnings("ignore", message="Failed to load spaCy")
warnings.filterwarnings("ignore", message="fastembed not installed")
warnings.filterwarnings("ignore", message="Payload indexes have no effect")


class MemoryStore:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        os.environ["OPENAI_API_KEY"] = settings.openrouter_api_key
        os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"
        self.m = Memory.from_config({
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "user_memories",
                    "path": settings.mem0_path,
                },
            },
        })
        self._conversations: dict[str, list[dict]] = {}

    def store_memory(self, user_id: str, text: str, memory_type: str = "fact", importance: int = 5, **kwargs):
        self.m.add(
            text,
            user_id=user_id,
            infer=False,
            metadata={"type": memory_type, "importance": str(importance)},
        )
        logger.info(f"Memory stored | user={user_id} type={memory_type} importance={importance}")

    def retrieve_memories(self, user_id: str, query: str, top_k: int = None) -> list[dict]:
        if top_k is None:
            top_k = settings.retrieval_top_k
        results = self.m.search(query, filters={"user_id": user_id}, top_k=top_k)
        memories = []
        for r in results.get("results", []):
            meta = r.get("metadata") or {}
            memories.append({
                "id": r.get("id", ""),
                "text": r.get("memory", ""),
                "metadata": meta,
                "distance": r.get("score", 0.0),
            })
        return memories

    def _get_by_type(self, user_id: str, memory_type: str) -> list[str]:
        results = self.m.get_all(filters={"user_id": user_id})
        items = []
        for r in results.get("results", []):
            if r.get("metadata", {}).get("type") == memory_type:
                items.append(r["memory"])
        return items

    def get_goals(self, user_id: str) -> list[dict]:
        return [{"content": g} for g in self._get_by_type(user_id, "goal")]

    def get_do_not_probe(self, user_id: str) -> list[str]:
        return self._get_by_type(user_id, "do_not_probe")

    def get_preferences(self, user_id: str) -> list[dict]:
        return [{"content": p} for p in self._get_by_type(user_id, "preference")]

    def store_interaction(self, user_id: str, persona: str, user_message: str, assistant_message: str) -> str:
        if user_id not in self._conversations:
            self._conversations[user_id] = []
        self._conversations[user_id].append({
            "persona": persona,
            "user_message": user_message,
            "assistant_message": assistant_message,
        })
        return str(len(self._conversations[user_id]) - 1)

    def get_interaction_history(self, user_id: str, limit: int = None) -> list[dict]:
        if limit is None:
            limit = settings.max_history
        return (self._conversations.get(user_id, [])[-limit:])

    def forget_by_query(self, user_id: str, query: str):
        results = self.m.search(query, filters={"user_id": user_id}, top_k=10)
        ids = [r["id"] for r in results.get("results", [])]
        for mem_id in ids:
            self.m.delete(mem_id)
        logger.info(f"Forget by query | user={user_id} query={query} deleted={len(ids)}")

    def forget_all(self, user_id: str):
        self.m.delete_all(user_id=user_id)
        self._conversations.pop(user_id, None)
        logger.info(f"Forget all | user={user_id}")

    def close(self, cleanup_locks: bool = False):
        try:
            if hasattr(self.m, "vector_store") and hasattr(self.m.vector_store, "client"):
                self.m.vector_store.client.close()
        except Exception:
            pass
        self.m.close()
        type(self)._instance = None
        if cleanup_locks:
            from src.config import _PROJECT_ROOT
            for lock_path in [
                str(_PROJECT_ROOT / "data" / "mem0" / ".lock"),
                os.path.expanduser("~/.mem0/migrations_qdrant/.lock"),
            ]:
                try:
                    if os.path.exists(lock_path):
                        os.remove(lock_path)
                except OSError:
                    pass
