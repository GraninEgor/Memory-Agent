import json
import re
from typing import Optional
from openai import OpenAI
from src.config import settings
from src.logger import logger


MEMORY_EXTRACTION_PROMPT = """You are a memory extraction system for a wellness coaching application.
Analyze the following conversation turn and extract structured memories.

For each memory, output a JSON object with these fields:
- "type": one of "fact", "goal", "preference", "do_not_probe", "pattern", "life_event"
- "content": a clear, concise statement about what was learned
- "importance": 1-10 (10 = most important)
- "category": one of "health", "family", "work", "emotions", "lifestyle", "relationships", "general"
- "do_not_probe": boolean — true ONLY if the user explicitly asked not to discuss this topic

Rules:
- "fact": objective information about the user (name, job, family, situation)
- "goal": something the user stated they want to achieve, with timeframe if given
- "preference": something the user likes or dislikes
- "do_not_probe": topics the user explicitly asked not to raise. Set do_not_probe=true and type="do_not_probe"
- "pattern": recurring behavior or emotional pattern
- "life_event": significant event (promotion, moving, health diagnosis, etc.)
- Only extract substantive information. Skip filler.
- If nothing substantive is shared, output an empty array.

Output ONLY valid JSON array. No explanation, no markdown.

Conversation turn:
User: {user_message}
Assistant: {assistant_message}"""


class MemoryExtractor:
    def __init__(self):
        self.client = None
        self.model = settings.llm_model
        if settings.openrouter_api_key:
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=settings.openrouter_api_key,
            )

    def extract(self, user_message: str, assistant_message: str) -> list[dict]:
        if not self.client:
            logger.debug("No API key configured, skipping memory extraction")
            return []
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": MEMORY_EXTRACTION_PROMPT},
                    {"role": "user", "content": f"User: {user_message}\nAssistant: {assistant_message}"},
                ],
                temperature=0.1,
                max_tokens=1000,
            )
            content = response.choices[0].message.content.strip()
            content = re.sub(r"^```json\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
            content = content.strip()
            # Find the first [ ... ] JSON array in the response
            array_match = re.search(r"\[.*?\]", content, re.DOTALL)
            if array_match:
                content = array_match.group()
            memories = json.loads(content)
            if isinstance(memories, list):
                logger.info(f"Extracted {len(memories)} memories from conversation turn")
                return memories
            return []
        except (json.JSONDecodeError, KeyError, AttributeError) as e:
            logger.warning(f"Memory extraction failed: {e}")
            return []
