import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import pytest

from src.cluster_labeling.bertopic_labeler import bertopic_terms
from src.cluster_labeling.cluster_tfidf import cluster_tfidf, top_terms
from src.cluster_labeling.labeler import REVIEW_FILE
from src.cluster_labeling.llm_labeler import LLMLabeler, parse_reply
from src.pipeline import discover_themes


@pytest.fixture
def server():
    """A stand-in LLM server on this computer."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, self.headers.get("Authorization"), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            content = 'Sure! {"name": "Inner Courage", "description": "About courage."}'
            body = {"message": {"content": content}, "choices": [{"message": {"content": content}}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}", seen
    http.shutdown()


def test_cluster_tfidf_prefers_distinctive_words():
    table = cluster_tfidf(["भयं धैर्यं कर्म", "भयं कर्म", "भक्तिः कर्म", "भक्तिः कर्म"], np.array([0, 0, 1, 1]))
    assert top_terms(table, 0, 1) == ["भयं"] and top_terms(table, 1, 1) == ["भक्तिः"]
    assert table.set_index(["cluster", "term"]).loc[(0, "भयं"), "share"] == 1
    assert set(cluster_tfidf(["a word", "b word"], np.array([-1, 0]))["cluster"]) == {0}


def test_bertopic_keeps_our_clusters():
    pytest.importorskip("bertopic")
    texts = ["brave self-control"] * 3 + ["kṛṣṇa devotion"] * 5
    terms = bertopic_terms(texts, np.random.default_rng(0).normal(size=(8, 4)), np.array([0] * 3 + [1] * 5))
    assert set(terms) == {0, 1}
    assert "self-control" in terms[0] and "kṛṣṇa" in terms[1]


def test_reply_parsing():
    assert parse_reply('```json\n{"name": "Duty", "description": "x"}\n```').name == "Duty"
    for bad in ("no json", '{"description": "x"}'):
        with pytest.raises(ValueError):
            parse_reply(bad)


@pytest.mark.parametrize("provider, path", [("ollama", "/api/chat"), ("openai_compatible", "/chat/completions")])
def test_llm_providers(server, provider, path):
    url, seen = server
    reply = LLMLabeler(provider, "m", url, api_key="k").suggest("theme", ["fear"], ["भयं"], ["A verse."])
    assert reply.name == "Inner Courage"
    assert seen[0][0] == path and seen[0][1] == "Bearer k" and "भयं" in seen[0][2]["messages"][0]["content"]


def test_unreachable_llm_is_skipped():
    labeler = LLMLabeler("ollama", "m", "http://127.0.0.1:9", timeout=2)
    assert labeler.suggest("theme", [], [], []) is None and labeler.offline


def test_labels_combine_signals_and_reviews_survive(config, verses, generator, server):
    url, _ = server
    llm = config.with_overrides({"model_config.llm.provider": "ollama", "model_config.llm.base_url": url})
    labels = discover_themes(verses, llm, generator).labels
    assert labels["suggested_label"].iloc[0] == "Inner Courage" and labels["label_source"].str.contains("LLM").all()
    names = labels.loc[labels["level"] == "theme", "label"]
    assert names.is_unique
    path = config.output_dir("clusters") / REVIEW_FILE
    review = pd.read_excel(path)
    review["final_label"] = review["final_label"].astype(object)
    review.loc[0, "final_label"] = "Reviewed Name"
    review.to_excel(path, index=False)
    again = discover_themes(verses, config, generator)
    assert again.labels["label"].iloc[0] == "Reviewed Name"
    assert "Reviewed Name" in set(again.verses["theme"])
    # Different clusters: the review must not be applied, and the old file is kept.
    other = discover_themes(verses, config.with_overrides({"hierarchy.n_themes": 4}), generator)
    assert "Reviewed Name" not in set(other.labels.loc[other.labels["verses"] != again.labels["verses"].iloc[0], "label"])
