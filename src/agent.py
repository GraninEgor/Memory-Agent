from typing import Iterator, Literal, Optional
from openai import OpenAI
from src.config import settings
from src.logger import logger
from src.memory.store import MemoryStore
from src.memory.extractor import MemoryExtractor
from src.memory.retriever import MemoryRetriever
from src.personas.definitions import get_persona, list_personas


class MindlyAgent:
    def __init__(self):
        self.store = MemoryStore()
        self.extractor = MemoryExtractor()
        self.retriever = MemoryRetriever(self.store)
        self.client = None
        if settings.openrouter_api_key:
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=settings.openrouter_api_key,
            )

    @staticmethod
    def _sanitize(s: str) -> str:
        return s.encode("utf-8", errors="replace").decode("utf-8")

    def _build_system_prompt(self, user_id: str, persona_id: str, message: str) -> str:
        persona = get_persona(persona_id)
        context = self.retriever.build_context(user_id, message)
        parts = [persona.system_prompt]
        if context["history_context"]:
            parts.append(context["history_context"])
        if context["memory_context"]:
            parts.append(context["memory_context"])
        if context["goals_context"]:
            parts.append(context["goals_context"])
        if context["preferences_context"]:
            parts.append(context["preferences_context"])
        if context["do_not_probe_context"]:
            parts.append(context["do_not_probe_context"])
        parts.append(
            "Use the above context to inform your response. "
            "Reference relevant past conversations naturally.\n"
            "DO NOT proactively bring up topics in the 'do_not_probe' section."
        )
        return "\n\n".join(parts)

    def chat(
        self,
        user_id: str,
        persona: str,
        message: str,
        stream: bool = True,
    ) -> Iterator[str] | str:
        user_id = self._sanitize(user_id)
        message = self._sanitize(message)
        logger.info(f"Chat | user={user_id} persona={persona} message='{message[:100]}' stream={stream}")
        system_prompt = self._build_system_prompt(user_id, persona, message)
        history = self.store.get_interaction_history(user_id)
        messages = [{"role": "system", "content": system_prompt}]
        for h in history[-5:]:
            messages.append({"role": "user", "content": h["user_message"]})
            messages.append({"role": "assistant", "content": h["assistant_message"]})
        messages.append({"role": "user", "content": message})

        if stream:
            return self._stream_response(user_id, persona, message, messages)
        else:
            return self._non_stream_response(user_id, persona, message, messages)

    def _stream_response(self, user_id: str, persona: str, message: str, messages: list) -> Iterator[str]:
        if not self.client:
            yield "API key not configured. Set OPENROUTER_API_KEY in .env"
            return
        response = self.client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            stream=True,
            temperature=0.7,
            max_tokens=2048,
        )
        collected = []
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                collected.append(content)
                yield content
        full_response = "".join(collected)
        interaction_id = self.store.store_interaction(user_id, persona, message, full_response)
        extracted = self.extractor.extract(message, full_response)
        for mem in extracted:
            self.store.store_memory(
                user_id=user_id,
                text=mem.get("content", ""),
                memory_type=mem.get("type", "fact"),
                importance=mem.get("importance", 5),
                category=mem.get("category", "general"),
                do_not_probe=mem.get("do_not_probe", False),
                source_interaction_id=interaction_id,
            )
        logger.info(f"Stream complete | user={user_id} tokens={len(collected)}")

    def _non_stream_response(self, user_id: str, persona: str, message: str, messages: list) -> str:
        if not self.client:
            return "API key not configured. Set OPENROUTER_API_KEY in .env"
        response = self.client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            stream=False,
            temperature=0.7,
            max_tokens=2048,
        )
        full_response = response.choices[0].message.content
        interaction_id = self.store.store_interaction(user_id, persona, message, full_response)
        extracted = self.extractor.extract(message, full_response)
        for mem in extracted:
            self.store.store_memory(
                user_id=user_id,
                text=mem.get("content", ""),
                memory_type=mem.get("type", "fact"),
                importance=mem.get("importance", 5),
                category=mem.get("category", "general"),
                do_not_probe=mem.get("do_not_probe", False),
                source_interaction_id=interaction_id,
            )
        return full_response

    def forget(self, user_id: str, query: str | Literal["all"]) -> None:
        user_id = self._sanitize(user_id)
        logger.info(f"Forget | user={user_id} query='{query}'")
        if query == "all":
            self.store.forget_all(user_id)
        else:
            self.store.forget_by_query(user_id, query)

    def list_available_personas(self) -> list[dict]:
        return [{"id": p.id, "name": p.name, "description": p.description} for p in list_personas()]
