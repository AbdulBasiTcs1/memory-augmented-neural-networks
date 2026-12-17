"""Level 4: RAG-style generalisation.

Facts are stored and retrieved (TF-IDF, multi-hop), then a reasoner
answers over the retrieved facts. The reasoner is an LLM when an API
key is present in the environment, otherwise a clearly labelled
rule-based extractive fallback. See docs/GENERALISATION.md.
"""

from src.rag.pipeline import RAGPipeline
from src.rag.reasoner import (
    ExtractiveFallbackReasoner,
    LLMReasoner,
    default_reasoner,
    strict_one_word,
)
from src.rag.retriever import TfidfRetriever

__all__ = [
    "RAGPipeline",
    "TfidfRetriever",
    "ExtractiveFallbackReasoner",
    "LLMReasoner",
    "default_reasoner",
    "strict_one_word",
]
