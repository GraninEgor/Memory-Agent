from src.memory.store import MemoryStore
from src.logger import logger


class MemoryRetriever:
    def __init__(self, store: MemoryStore):
        self.store = store

    def build_context(self, user_id: str, query: str) -> dict:
        memories = self.store.retrieve_memories(user_id, query)
        goals = self.store.get_goals(user_id)
        preferences = self.store.get_preferences(user_id)
        do_not_probe = self.store.get_do_not_probe(user_id)
        history = self.store.get_interaction_history(user_id)

        memory_context = ""
        if memories:
            lines = [f"[{m['metadata'].get('type', 'fact')}] (importance: {m['metadata'].get('importance', '?')}) {m['text']}" for m in memories]
            memory_context = "## Known facts about the user:\n" + "\n".join(lines)

        goals_context = ""
        if goals:
            goals_context = "## User goals:\n" + "\n".join(f"- {g['content']}" for g in goals)

        preferences_context = ""
        if preferences:
            preferences_context = "## User preferences:\n" + "\n".join(f"- {p['content']}" for p in preferences)

        do_not_probe_context = ""
        if do_not_probe:
            do_not_probe_context = "## Topics to NEVER proactively raise:\n" + "\n".join(f"- {d}" for d in do_not_probe)

        history_context = ""
        if history:
            lines = []
            for h in history[-5:]:
                lines.append(f"User: {h['user_message']}")
                lines.append(f"Assistant: {h['assistant_message']}")
            history_context = "## Recent conversation history:\n" + "\n".join(lines)

        logger.info(f"Context built | user={user_id} memories={len(memories)} goals={len(goals)} dnps={len(do_not_probe)}")

        return {
            "memory_context": memory_context,
            "goals_context": goals_context,
            "preferences_context": preferences_context,
            "do_not_probe_context": do_not_probe_context,
            "history_context": history_context,
        }
