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
      Sends the retrieved facts + question to an LLM API using
      only the standard library. Gemini is checked first because
      it has a free tier (GEMINI_API_KEY or GOOGLE_API_KEY, from
      Google AI Studio), then OpenAI, then Anthropic. The key
      lives only in the server environment, never in frontend
      code or in this repo. Raises a clear error if no key is
      set. It is never called with a fake key and its output is
      never faked.

Strict one-word contract: the prompt demands exactly one word,
and the reply is validated on the server before it can reach
the frontend. A reply with more than one word, or a word that
does not appear in the retrieved facts, is retried once with a
correction prompt and then rejected, so the caller can fall
back instead of showing a sentence or a hallucinated place.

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
_WHO_HAS = re.compile(r"^who (?:has|holds|is holding|picked up) (?:the )?(\w+)$")
_WHAT_HAS = re.compile(
    r"^what (?:does (\w+) have|is (\w+) (?:holding|carrying))$")
_WHO_IN = re.compile(r"^who is in (?:the )?(\w+)$")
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
        m = _WHO_HAS.match(q)
        if m:
            return object_holder.get(m.group(1)) or ""
        m = _WHAT_HAS.match(q)
        if m:
            person = m.group(1) or m.group(2)
            held = [obj for obj, holder in object_holder.items()
                    if holder == person]
            return held[-1] if held else ""
        m = _WHO_IN.match(q)
        if m:
            people = [person for person, place
                      in person_location.items() if place == m.group(1)]
            return people[-1] if people else ""
        return ""


_ONE_WORD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def strict_one_word(text, facts):
    """Return the single answer word, or None if the reply breaks
    the contract: more than one word, punctuation inside the word,
    or a word that appears in none of the facts (hallucination).
    The words "unknown", "yes" and "no" are allowed even though
    they may not appear in the facts, so yes/no questions and
    unanswerable questions still show exactly one word.
    """
    cleaned = (text or "").strip().strip("\"'`").strip()
    cleaned = cleaned.rstrip(".!?")
    if not _ONE_WORD.match(cleaned):
        return None
    word = cleaned.lower()
    if word in {"unknown", "yes", "no"}:
        return word
    fact_words = set()
    for fact in facts:
        fact_words.update(tokenize(fact))
    return word if word in fact_words else None


class LLMReasoner:
    """LLM reasoning over retrieved facts via a provider API.

    Provider is chosen by which key is present, in this order:
      GEMINI_API_KEY / GOOGLE_API_KEY -> Gemini (free tier,
          default model gemini-2.5-flash, override GEMINI_MODEL)
      OPENAI_API_KEY    -> OpenAI chat completions (gpt-4o-mini)
      ANTHROPIC_API_KEY -> Anthropic messages (claude-haiku)
    RAG_LLM_MODEL overrides the model for any provider.
    """

    name = "llm"

    def __init__(self):
        self.gemini_key = (os.environ.get("GEMINI_API_KEY")
                           or os.environ.get("GOOGLE_API_KEY"))
        self.openai_key = os.environ.get("OPENAI_API_KEY")
        self.anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
        if not (self.gemini_key or self.openai_key
                or self.anthropic_key):
            raise RuntimeError(
                "No LLM API key in environment. Set GEMINI_API_KEY "
                "(free, from Google AI Studio), OPENAI_API_KEY or "
                "ANTHROPIC_API_KEY to use LLMReasoner, or use "
                "ExtractiveFallbackReasoner.")
        if self.gemini_key:
            self.provider = "gemini"
            default_model = os.environ.get(
                "GEMINI_MODEL", "gemini-2.5-flash")
        elif self.openai_key:
            self.provider = "openai"
            default_model = "gpt-4o-mini"
        else:
            self.provider = "anthropic"
            default_model = "claude-3-5-haiku-latest"
        self.model = os.environ.get("RAG_LLM_MODEL", default_model)
        self.name = f"{self.provider}:{self.model}"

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
            "Work out the answer silently from the facts: follow "
            "who holds what, who moves where, what is dropped, "
            "and let later facts override earlier ones. Then "
            "reply with exactly one word and nothing else. The "
            "one word may be a person, place, object, colour, "
            "number or any other single word copied exactly from "
            "the facts, whichever answers the question. For a "
            "yes or no question, reply with the one word yes or "
            "the one word no. No sentence, no punctuation, no "
            "explanation, no extra words. If the facts do not "
            "answer the question, or the true answer needs more "
            "than one word, reply with the one word: unknown"
        )

    def _call(self, prompt):
        if self.provider == "gemini":
            return self._call_gemini(prompt)
        if self.provider == "openai":
            return self._call_openai(prompt)
        return self._call_anthropic(prompt)

    def answer(self, question, facts):
        prompt = self.build_prompt(question, facts)
        word = strict_one_word(self._call(prompt), facts)
        if word is not None:
            return word
        # One correction retry, then reject so the caller falls
        # back rather than showing more than one word.
        retry = (prompt + "\n\nYour previous reply broke the "
                 "rule. Reply again with exactly one word only, "
                 "copied from the facts, or the one word: unknown")
        word = strict_one_word(self._call(retry), facts)
        if word is None:
            raise ValueError(
                "LLM reply was not a strict one-word answer "
                "grounded in the facts.")
        return word

    def _call_gemini(self, prompt):
        model = self.model.removeprefix("models/")
        data = self._post_json(
            "https://generativelanguage.googleapis.com/v1beta/"
            f"models/{model}:generateContent",
            {"contents": [{"parts": [{"text": prompt}]}],
             "generationConfig": {
                 "temperature": 0,
                 "maxOutputTokens": 16,
                 "responseMimeType": "text/plain",
                 "thinkingConfig": {"thinkingBudget": 0},
             }},
            {"x-goog-api-key": self.gemini_key},
        )
        parts = (data.get("candidates", [{}])[0]
                 .get("content", {}).get("parts", []))
        return "".join(p.get("text", "") for p in parts)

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
