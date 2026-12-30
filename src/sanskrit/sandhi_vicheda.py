"""Sandhi-Vicheda (splitting joined Sanskrit words) behind one interface.

No neural model ships with this project. The IIT Delhi code
(https://github.com/IITD-DataScience/Sandhi_Prakarana, GPL-3.0) is a training
script: it publishes no trained weights and no web API. Connect it, or any other
splitter, with one of these providers:

* ``command``: a program you supply, called as a separate process.
* ``http``: a service you host.
* ``lookup``: a file of known splits, in that project's ``word => a+b`` format.

``fallback`` uses only the rule that an avagraha marks a word boundary
(``Xोऽपि`` -> ``Xो अपि``) and otherwise leaves words whole.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path

import requests

from src.data_processing.preprocessing import sanskrit_for_nlp
from src.utils.config import Config

logger = logging.getLogger(__name__)


class SandhiSplitter(ABC):
    """Maps words to their parts. Words it cannot split are simply left out."""

    name = "base"

    @abstractmethod
    def split_words(self, words: list[str]) -> dict[str, list[str]]: ...


class FallbackSplitter(SandhiSplitter):
    """Restores the elided "a" after an avagraha. Makes no other guesses."""

    name = "fallback"

    def split_words(self, words: list[str]) -> dict[str, list[str]]:
        result = {}
        for word in words:
            pieces = re.fullmatch(r"(.+[ोे])ऽ([\u0904-\u0939].*|[\u0900-\u0903].*)", word)
            if pieces and "ऽ" not in pieces.group(2):
                rest = pieces.group(2)
                result[word] = [pieces.group(1), rest if rest[0] == "अ" else "अ" + rest]
        return result


class LookupSplitter(SandhiSplitter):
    """Known splits from a UTF-8 file with lines such as ``word => part+part``."""

    name = "lookup"

    def __init__(self, path: Path):
        self.table: dict[str, list[str]] = {}
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            if "=>" not in line:
                continue
            word, split = line.split("=>", 1)
            word, parts = sanskrit_for_nlp(word), [sanskrit_for_nlp(p) for p in split.split("+")]
            if word and " " not in word and len(parts) > 1 and all(parts):
                self.table.setdefault(word, " ".join(parts).split())
        if not self.table:
            raise ValueError(f"No 'word => part+part' lines found in {path}")

    def split_words(self, words: list[str]) -> dict[str, list[str]]:
        return {word: self.table[word] for word in words if word in self.table}


def _check_reply(reply: object, words: list[str]) -> dict[str, list[str]]:
    if not isinstance(reply, dict):
        raise ValueError("expected a JSON object of {word: [parts]}")
    wanted = set(words)
    return {
        word: parts
        for word, parts in reply.items()
        if word in wanted and isinstance(parts, list) and parts and all(isinstance(p, str) and p.strip() for p in parts)
    }


class CommandSplitter(SandhiSplitter):
    """Runs an external program: JSON list on stdin, JSON {word: [parts]} on stdout."""

    name = "command"

    def __init__(self, command: list[str], timeout: float = 120):
        if not command or isinstance(command, str):
            raise ValueError("sandhi.command must be a list, e.g. [python, my_splitter.py]")
        self.command, self.timeout = [str(part) for part in command], timeout

    def split_words(self, words: list[str]) -> dict[str, list[str]]:
        done = subprocess.run(
            self.command,
            input=json.dumps(words, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=self.timeout,
            check=True,
        )
        return _check_reply(json.loads(done.stdout), words)


class HttpSplitter(SandhiSplitter):
    """POSTs {"words": [...]} to a configured URL and expects {word: [parts]}."""

    name = "http"

    def __init__(self, endpoint: str, timeout: float = 120):
        if not endpoint:
            raise ValueError("sandhi.endpoint is not set")
        self.endpoint, self.timeout = endpoint, timeout

    def split_words(self, words: list[str]) -> dict[str, list[str]]:
        reply = requests.post(self.endpoint, json={"words": words}, timeout=self.timeout)
        reply.raise_for_status()
        return _check_reply(reply.json(), words)


def build_splitter(config: Config) -> SandhiSplitter:
    settings = config.get("sandhi", {}) or {}
    provider, timeout = settings.get("provider", "fallback"), settings.get("timeout_seconds", 120)
    if provider == "fallback":
        return FallbackSplitter()
    try:
        if provider == "lookup":
            if not settings.get("lookup_file"):
                raise ValueError("sandhi.lookup_file is not set")
            return LookupSplitter(config.resolve(settings["lookup_file"]))
        if provider == "command":
            return CommandSplitter(settings.get("command"), timeout)
        if provider == "http":
            return HttpSplitter(settings.get("endpoint"), timeout)
    except (OSError, ValueError) as error:
        logger.warning("Sandhi provider '%s' unavailable (%s); using the fallback.", provider, error)
        return FallbackSplitter()
    raise ValueError(f"Unknown sandhi.provider '{provider}'")


class SandhiSegmenter:
    """Segments whole texts. Unsplit words go through the fallback rule."""

    def __init__(self, splitter: SandhiSplitter):
        self.splitter = splitter
        self.fallback = FallbackSplitter()
        self.provider_used = splitter.name

    def __call__(self, texts: Iterable[str]) -> list[str]:
        texts = [sanskrit_for_nlp(text) for text in texts]
        words = sorted({word for text in texts for word in text.split()})
        splits: dict[str, list[str]] = {}
        if words:
            try:
                splits = self.splitter.split_words(words)
            except (requests.RequestException, subprocess.SubprocessError, OSError, ValueError) as error:
                logger.warning("Sandhi provider '%s' failed (%s); using the fallback.", self.splitter.name, error)
                self.provider_used = "fallback"
            splits = {**self.fallback.split_words([w for w in words if w not in splits]), **splits}
        return [" ".join(part for word in text.split() for part in splits.get(word, [word])) for text in texts]


def build_segmenter(config: Config) -> SandhiSegmenter:
    return SandhiSegmenter(build_splitter(config))
