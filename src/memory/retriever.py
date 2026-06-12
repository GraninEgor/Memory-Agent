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
        interaction_history = self.store.get_interaction_history(user_id)

        memory_context = ""
        if memories:
            memory_lines = []
            for m in memories:
                meta = m["metadata"]
                memory_lines.append(f"[{meta.get('type', 'fact')}] (importance: {meta.get('importance', '?')}) {m['text']}")
            memory_context = "## Known facts about the user:\n" + "\n".join(memory_lines)

        goals_context = ""
        if goals:
            goals_lines = [f"- {g['content']}" + (f" (deadline: {g['deadline']})" if g.get('deadline') else "") for g in goals]
            goals_context = "## User goals:\n" + "\n".join(goals_lines)

        preferences_context = ""
        if preferences:
            pref_lines = [f"- {p['content']}" for p in preferences]
            preferences_context = "## User preferences:\n" + "\n".join(pref_lines)

        do_not_probe_context = ""
        if do_not_probe:
            do_not_probe_context = "## Topics to NEVER proactively raise:\n" + "\n".join(f"- {d}" for d in do_not_probe)

        history_context = ""
        if interaction_history:
            history_lines = []
            for h in interaction_history[-5:]:
                history_lines.append(f"User: {h['user_message']}")
                history_lines.append(f"Assistant: {h['assistant_message']}")
            history_context = "## Recent conversation history:\n" + "\n".join(history_lines)

        logger.info(f"Memory context built for user={user_id}: {len(memories)} memories, {len(goals)} goals, {len(preferences)} preferences, {len(do_not_probe)} do-not-probe items")

        return {
            "memory_context": memory_context,
            "goals_context": goals_context,
            "preferences_context": preferences_context,
            "do_not_probe_context": do_not_probe_context,
            "history_context": history_context,
        }
