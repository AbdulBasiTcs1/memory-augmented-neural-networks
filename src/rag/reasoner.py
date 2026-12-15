"""Reasoning step for the Level 4 RAG module.

Clean interface: a Reasoner takes the question plus retrieved facts
(in story order) and returns one answer word.

Two implementations:

  ExtractiveFallbackReasoner
      Deterministic, rule-based, open-vocabulary. It parses generic
      sentence patterns ("X is in the Y", "X has the Z",
      "X picked up the Z", "X dropped the Z", movement verbs) where
      X/Y/Z can be ANY words, simulates the timeline, and answers
      where-questions. This is NOT an LLM and does not pretend to
      be one. It exists so the pipeline runs and is testable in this
      VM with no API key, and it shows exactly which part an LLM
      replaces.

  LLMReasoner
      Sends the retrieved facts + question to an LLM API
      (OpenAI or Anthropic) using only the standard library.
      Requires OPENAI_API_KEY or ANTHROPIC_API_KEY in the
      environment; raises a clear error if neither is set. It is
      never called with a fake key and its output is never faked.

Plugging in an LLM = set one environment variable. Nothing else in
the pipeline changes.
"""

import json
import os
import re
import urllib.request

from src.rag.retriever import tokenize

_MOVE = re.compile(
    r"^(\w+) (?:moved|went back|went|journeyed|travelled) "
    r"to (?:the )?(\w+)$")
_IS_IN = re.compile(r"^(\w+) is in (?:the )?(\w+)$")
_PICKUP = re.compile(
    r"^(\w+) (?:picked up|got|took|grabbed|has) (?:the )?(\w+)"
    r"(?: there)?$")
_DROP = re.compile(
    r"^(\w+) (?:dropped|left|discarded|put down) (?:the )?(\w+)"
    r"(?: there)?$")
_WHERE_PERSON = re.compile(r"^where is (\w+)$")
_WHERE_OBJECT = re.compile(r"^where is the (\w+)$")
_WHERE_BEFORE = re.compile(r"^where was the (\w+) before the (\w+)$")


def _normalise(sentence):
    return " ".join(tokenize(sentence))


class ExtractiveFallbackReasoner:
    """Rule-based timeline simulation over retrieved facts.

    Facts must be given in story order. Entities are open-vocabulary:
    whatever word fills the person/place/object slot is tracked.
    """

    name = "extractive-fallback (rule-based, not an LLM)"

    def answer(self, question, facts):
        person_location = {}   # person -> current place
        object_holder = {}     # object -> person or None
        object_location = {}   # object -> place (when dropped/known)
        # For "where was the X before the Y": record the object's
        # location history as (place) sequence.
        object_history = {}

        def note_object_location(obj):
            holder = object_holder.get(obj)
            place = (person_location.get(holder) if holder
                     else object_location.get(obj))
            if place:
                hist = object_history.setdefault(obj, [])
                if not hist or hist[-1] != place:
                    hist.append(place)

        for fact in facts:
            text = _normalise(fact)
            m = _MOVE.match(text) or _IS_IN.match(text)
            if m:
                person_location[m.group(1)] = m.group(2)
                for obj, holder in object_holder.items():
                    if holder == m.group(1):
                        note_object_location(obj)
                continue
            m = _PICKUP.match(text)
            if m:
                object_holder[m.group(2)] = m.group(1)
                note_object_location(m.group(2))
                continue
            m = _DROP.match(text)
            if m:
                person, obj = m.group(1), m.group(2)
                if person in person_location:
                    object_location[obj] = person_location[person]
                object_holder[obj] = None
                note_object_location(obj)
                continue

        q = _normalise(question)
        m = _WHERE_BEFORE.match(q)
        if m:
            obj, place = m.group(1), m.group(2)
            hist = object_history.get(obj, [])
            if place in hist:
                # "Before the Y" means before the most recent arrival
                # at Y, so use the last occurrence in the history.
                idx = len(hist) - 1 - hist[::-1].index(place)
                if idx > 0:
                    return hist[idx - 1]
            return hist[0] if hist else ""
        m = _WHERE_OBJECT.match(q)
        if m:
            obj = m.group(1)
            holder = object_holder.get(obj)
            if holder and holder in person_location:
                return person_location[holder]
            return object_location.get(obj, "")
        m = _WHERE_PERSON.match(q)
        if m:
            return person_location.get(m.group(1), "")
        return ""


class LLMReasoner:
    """LLM reasoning over retrieved facts via a provider API.

    Provider is chosen by which key is present:
      OPENAI_API_KEY    -> OpenAI chat completions (gpt-4o-mini)
      ANTHROPIC_API_KEY -> Anthropic messages (claude-haiku)
    Model names can be overridden with RAG_LLM_MODEL.
    """

    name = "llm"

    def __init__(self):
        self.openai_key = os.environ.get("OPENAI_API_KEY")
        self.anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
        if not (self.openai_key or self.anthropic_key):
            raise RuntimeError(
                "No LLM API key in environment. Set OPENAI_API_KEY "
                "or ANTHROPIC_API_KEY to use LLMReasoner, or use "
                "ExtractiveFallbackReasoner.")
        self.provider = "openai" if self.openai_key else "anthropic"
        self.model = os.environ.get(
            "RAG_LLM_MODEL",
            "gpt-4o-mini" if self.provider == "openai"
            else "claude-3-5-haiku-latest")

    @staticmethod
    def build_prompt(question, facts):
        numbered = "\n".join(f"{i + 1}. {fact}"
                             for i, fact in enumerate(facts))
        return (
            "You are answering a question about a short story. "
            "Use only the facts below, in order. Facts later in the "
            "list override earlier ones.\n\n"
            f"Facts:\n{numbered}\n\n"
            f"Question: {question}\n\n"
            "Answer with exactly one word: the place name. "
            "No explanation."
        )

    def answer(self, question, facts):
        prompt = self.build_prompt(question, facts)
        if self.provider == "openai":
            text = self._call_openai(prompt)
        else:
            text = self._call_anthropic(prompt)
        tokens = tokenize(text)
        return tokens[0] if tokens else ""

    def _post_json(self, url, payload, headers):
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    def _call_openai(self, prompt):
        data = self._post_json(
            "https://api.openai.com/v1/chat/completions",
            {"model": self.model,
             "messages": [{"role": "user", "content": prompt}],
             "temperature": 0},
            {"Authorization": f"Bearer {self.openai_key}"},
        )
        return data["choices"][0]["message"]["content"]

    def _call_anthropic(self, prompt):
        data = self._post_json(
            "https://api.anthropic.com/v1/messages",
            {"model": self.model, "max_tokens": 16,
             "messages": [{"role": "user", "content": prompt}]},
            {"x-api-key": self.anthropic_key,
             "anthropic-version": "2023-06-01"},
        )
        return data["content"][0]["text"]


def default_reasoner():
    """LLM if a key is available, else the labelled fallback."""
    try:
        return LLMReasoner()
    except RuntimeError:
        return ExtractiveFallbackReasoner()
