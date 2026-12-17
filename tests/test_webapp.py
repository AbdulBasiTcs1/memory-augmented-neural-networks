"""Smoke tests for the Terminal web app (app/main.py).

Run: python -m pytest tests/test_webapp.py
The two prediction tests load the real saved checkpoints, so they take
longer than the rest. Everything asserted here is checked against the
benchmark CSVs and the known Mary and John example, never against
numbers typed into the test by hand from memory.
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)
ROOT = Path(__file__).resolve().parent.parent

MARY_JOHN = {
    "story": (
        "Mary moved to the bathroom. John went to the hallway. "
        "Mary travelled to the office."
    ),
    "question": "Where is Mary?",
}


def _master():
    with open(ROOT / "experiments" / "lab4_master_comparison.csv", newline="") as f:
        return {r["model"]: r for r in csv.DictReader(f)}


def test_health():
    assert client.get("/api/health").json() == {"status": "ok"}


def test_index_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "Memory Augmented Neural Networks" in res.text


def test_results_match_benchmark_csv():
    data = client.get("/api/results").json()
    master = _master()
    by_key = {m["key"]: m for m in data["models"]}
    for key, row in master.items():
        assert by_key[key]["accuracy"] == float(row["accuracy"])
        assert by_key[key]["params"] == int(row["params"])
    assert len(data["ablations"]) == 4
    proposed_tasks = [t for t in data["per_task"] if t["model"] == "proposed"][0]
    assert proposed_tasks["tasks"]["1"] == 1.0


def test_samples_are_real_test_stories():
    samples = client.get("/api/samples").json()["samples"]
    assert 4 <= len(samples) <= 6
    for s in samples:
        assert s["sentences"] and s["question"].endswith("?")
        assert s["answer"] in {
            "bathroom", "bedroom", "garden", "hallway", "kitchen", "office"
        }
    hard = [
        s for s in samples
        if s["task"] in (2, 3)
        and s["proposed_prediction"] == s["answer"]
        and s["lstm_prediction"] != s["answer"]
    ]
    assert hard, "samples must include a Task 2 or 3 story the LSTM misses"


def test_challenges_contrast():
    challenges = client.get("/api/challenges").json()["challenges"]
    assert len(challenges) >= 4
    for c in challenges:
        assert c["task"] in (2, 3)
        assert c["proposed_prediction"] == c["answer"]
        assert c["lstm_prediction"] != c["answer"]


def test_chat_answers_from_facts_and_falls_back():
    res = client.post("/api/chat", json={"message": "Did label smoothing help?"})
    body = res.json()
    assert body["matched"] == "label_smoothing"
    assert "did not help" in body["reply"]
    res = client.post("/api/chat", json={"message": "What is the capital of France?"})
    assert res.json()["matched"] is None


def test_predict_rejects_empty_input():
    res = client.post(
        "/api/predict", json={"story": "", "question": "Where is Mary?", "model": "proposed"}
    )
    assert res.status_code == 400
    assert "empty" in res.json()["detail"]
    res = client.post(
        "/api/predict", json={"story": "Mary moved to the bathroom.", "question": "", "model": "lstm"}
    )
    assert res.status_code == 400


def test_predict_proposed_mary_john_with_all_hops():
    res = client.post("/api/predict", json=dict(MARY_JOHN, model="proposed"))
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] == "office"
    assert body["explanation"]["top_sentence"] == "Mary travelled to the office."
    assert len(body["hop_attention"]) == 3
    for hop in body["hop_attention"]:
        assert len(hop) == len(body["sentences"]) == 3
        assert abs(sum(hop) - 1.0) < 1e-4


def test_predict_lstm_has_no_attention():
    res = client.post("/api/predict", json=dict(MARY_JOHN, model="lstm"))
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] == "office"
    assert body["attention"] is None
    assert "no attention" in body["attention_note"]


def test_predict_gemini_random_story_one_word_fallback(monkeypatch):
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY",
                "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    res = client.post("/api/predict", json={
        "story": ("John went to the park. Awais is in the library. "
                  "Awais has the book. Maaz is in the university. "
                  "Abbas has the racket. Abbas is in the laboratory."),
        "question": "Where is the book?",
        "model": "gemini",
    })
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] == "library"
    assert len(body["prediction"].split()) == 1
    assert body["one_word"] is True
    assert body["source"] == "fallback"
    assert body["confidence"] is None
    assert "Awais has the book." in body["retrieved_facts"]


def test_gemini_status_never_exposes_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    body = client.get("/api/gemini-status").json()
    assert body == {"configured": True, "provider": "gemini",
                    "model": "gemini-2.5-flash"}
    assert "test-key-not-real" not in str(body)
