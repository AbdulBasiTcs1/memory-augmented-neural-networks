"""Tests for the Level 4 RAG module. Pure Python + numpy."""

import os
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generalised.dataset import (  # noqa: E402
    ACCEPTANCE_ANSWER,
    ACCEPTANCE_QUESTION,
    ACCEPTANCE_STORY,
)
from src.rag import (  # noqa: E402
    ExtractiveFallbackReasoner,
    LLMReasoner,
    RAGPipeline,
    TfidfRetriever,
    default_reasoner,
)


def test_acceptance_story():
    pipeline = RAGPipeline()
    assert pipeline.answer(ACCEPTANCE_STORY,
                           ACCEPTANCE_QUESTION) == ACCEPTANCE_ANSWER


def test_retriever_finds_relevant_fact():
    facts = ["Mary moved to the bathroom.",
             "John went to the kitchen.",
             "Mary got the football there."]
    retriever = TfidfRetriever.index(facts)
    hits = retriever.retrieve("Where is the football?", k=2)
    assert hits and hits[0][1] == "Mary got the football there."


def test_multihop_chain_and_movement_updates():
    story = [
        "Sana picked up the telescope.",
        "Sana went to the mosque.",
        "Waleed is in the stadium.",
        "Sana dropped the telescope.",
        "Sana went to the cinema.",
    ]
    pipeline = RAGPipeline()
    # Dropped in the mosque; Sana moving on does not move the object.
    assert pipeline.answer(story, "Where is the telescope?") == "mosque"
    assert pipeline.answer(story, "Where is Sana?") == "cinema"


def test_where_before_question():
    story = [
        "Mary got the apple there.",
        "Mary moved to the garden.",
        "Mary travelled to the hallway.",
    ]
    # Mary starts unknown; apple picked up before garden move is
    # ambiguous in this toy, so use a fully specified chain instead.
    story = [
        "Mary moved to the kitchen.",
        "Mary got the apple there.",
        "Mary travelled to the hallway.",
    ]
    pipeline = RAGPipeline()
    assert pipeline.answer(
        story, "Where was the apple before the hallway?") == "kitchen"


def test_llm_reasoner_requires_key_and_prompt_is_built():
    with mock.patch.dict(os.environ, {}, clear=True):
        try:
            LLMReasoner()
            raise AssertionError("should have raised without a key")
        except RuntimeError:
            pass
        assert isinstance(default_reasoner(),
                          ExtractiveFallbackReasoner)
    prompt = LLMReasoner.build_prompt(
        "Where is the book?", ["Awais has the book."])
    assert "Awais has the book." in prompt
    assert "Where is the book?" in prompt
