"""Theme names and descriptions from an open-source LLM. Optional; off by default."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass

import requests

from src.utils.config import Config

logger = logging.getLogger(__name__)
MAX_VERSE_CHARS = 400

PROMPT = """You are helping an editor name a group of scripture verses that a clustering program put together.
Base the name only on the verses and terms below. Do not quote or invent verses.
If the verses share no clear idea, say so in the description.

Level: {level}
Representative terms: {terms}
Distinctive Sanskrit words: {sanskrit}
Verses:
{verses}

Reply with JSON only: {{"name": "2 to 4 words", "description": "one or two sentences"}}"""


@dataclass
class LabelSuggestion:
    name: str
    description: str


def parse_reply(text: str) -> LabelSuggestion:
    """Find the JSON object in a model's reply, which may have text around it."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object in the reply")
    data = json.loads(match.group())
    name = str(data.get("name") or "").strip().strip('"')
    if not name:
        raise ValueError("the reply has no name")
    return LabelSuggestion(name[:80], str(data.get("description") or "").strip()[:600])


class LLMLabeler:
    """Talks to Ollama or any OpenAI-compatible server (vLLM, llama.cpp, hosted)."""

    def __init__(self, provider: str, model_name: str, base_url: str, api_key: str = "", temperature: float = 0.2, timeout: float = 120):
        if provider not in ("ollama", "openai_compatible"):
            raise ValueError(f"Unknown llm.provider '{provider}'")
        self.provider, self.model_name, self.base_url = provider, model_name, base_url.rstrip("/")
        self.api_key, self.temperature, self.timeout = api_key, temperature, timeout
        self.offline = False

    @classmethod
    def from_config(cls, config: Config) -> LLMLabeler | None:
        s = config.get("model_config.llm", {}) or {}
        if s.get("provider", "none") == "none":
            return None
        key = os.environ.get(s.get("api_key_env") or "", "")
        return cls(s["provider"], s["model_name"], s["base_url"], key, s.get("temperature", 0.2), s.get("timeout_seconds", 120))

    def _ask(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        if self.provider == "ollama":
            url = f"{self.base_url}/api/chat"
            body = {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "format": "json",
                "options": {"temperature": self.temperature},
            }
        else:
            url = f"{self.base_url}/chat/completions"
            body = {"model": self.model_name, "messages": messages, "temperature": self.temperature}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        reply = requests.post(url, json=body, headers=headers, timeout=self.timeout)
        reply.raise_for_status()
        data = reply.json()
        return data["message"]["content"] if self.provider == "ollama" else data["choices"][0]["message"]["content"]

    def suggest(self, level: str, terms: list[str], sanskrit: list[str], verses: list[str]) -> LabelSuggestion | None:
        """A suggestion, or None if the model is unreachable or its reply is unusable."""
        if self.offline:
            return None
        prompt = PROMPT.format(
            level=level,
            terms=", ".join(terms) or "none",
            sanskrit=", ".join(sanskrit) or "none",
            verses="\n".join(f"- {verse[:MAX_VERSE_CHARS]}" for verse in verses),
        )
        try:
            return parse_reply(self._ask(prompt))
        except requests.RequestException as error:
            logger.warning("The LLM at %s cannot be used (%s); continuing without it.", self.base_url, type(error).__name__)
            self.offline = True
        except (ValueError, KeyError, IndexError, TypeError) as error:
            logger.warning("Ignored an unusable LLM reply: %s", error)
        return None
