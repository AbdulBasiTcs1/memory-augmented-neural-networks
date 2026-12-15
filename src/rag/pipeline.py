"""Level 4 RAG pipeline: store facts, retrieve, reason.

    pipeline = RAGPipeline()                 # fallback reasoner
    pipeline = RAGPipeline(LLMReasoner())    # needs an API key
    answer = pipeline.answer(story_sentences, question)

Retrieval is multi-hop: first retrieve facts matching the question,
then expand the query with the entities found in those facts and
retrieve again, so a two-fact chain ("Awais has the book" +
"Awais is in the library") is pulled in even though the second fact
shares no word with the question "Where is the book?". Retrieved
facts are handed to the reasoner in original story order, because
later facts override earlier ones.
"""

from src.rag.reasoner import ExtractiveFallbackReasoner
from src.rag.retriever import TfidfRetriever, tokenize

_STOP = {"the", "is", "in", "to", "where", "was", "before", "there",
         "has", "went", "moved", "back", "journeyed", "travelled",
         "picked", "up", "got", "took", "grabbed", "dropped",
         "left", "discarded", "put", "down"}


class RAGPipeline:
    def __init__(self, reasoner=None, top_k=40, hops=2):
        self.reasoner = reasoner or ExtractiveFallbackReasoner()
        self.top_k = top_k
        self.hops = hops

    def retrieve_facts(self, story_sentences, question):
        """Multi-hop retrieval. Returns facts in story order."""
        retriever = TfidfRetriever.index(story_sentences)
        found = {}
        query = question
        for _ in range(self.hops):
            for idx, fact, _score in retriever.retrieve(
                    query, k=self.top_k):
                found[idx] = fact
            entities = set()
            for fact in found.values():
                entities.update(
                    t for t in tokenize(fact) if t not in _STOP)
            query = question + " " + " ".join(sorted(entities))
        return [found[i] for i in sorted(found)]

    def answer(self, story_sentences, question):
        facts = self.retrieve_facts(story_sentences, question)
        return self.reasoner.answer(question, facts)
