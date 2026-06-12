"""
Naive baseline: no persistent memory, just context window stuffing.
Used as a lower-bound comparison against our memory architecture.
"""
from typing import Iterator, Optional
from openai import OpenAI
from src.config import settings
from src.logger import logger
from src.personas.definitions import get_persona


class BaselineAgent:
    def __init__(self):
        self.client = None
        if settings.openrouter_api_key:
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=settings.openrouter_api_key,
            )
        self.conversations = {}

    def chat(
        self,
        user_id: str,
        persona: str,
        message: str,
        stream: bool = False,
    ) -> Iterator[str] | str:
        logger.info(f"Baseline chat | user={user_id} persona={persona} message='{message[:100]}'")
        if not self.client:
            return "API key not configured. Set OPENROUTER_API_KEY in .env"

        persona_def = get_persona(persona)
        if user_id not in self.conversations:
            self.conversations[user_id] = []
        self.conversations[user_id].append({"role": "user", "content": message})

        messages = [{"role": "system", "content": persona_def.system_prompt}]
        for turn in self.conversations[user_id]:
            messages.append(turn)

        response = self.client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            stream=False,
            temperature=0.7,
            max_tokens=2048,
        )
        full_response = response.choices[0].message.content
        self.conversations[user_id].append({"role": "assistant", "content": full_response})
        return full_response

    def forget(self, user_id: str, query: str = "all"):
        self.conversations.pop(user_id, None)
        logger.info(f"Baseline forget | user={user_id}")
