"""Persist each completed RAG interaction once at the service boundary."""
class PersistedRAG:
    def __init__(self, rag, repository):
        self.rag = rag
        self.repository = repository

    def answer(self, query, *, context=None, mode=None):
        record = self.rag.answer(query, context=context, mode=mode)
        self.repository.save_interaction(record)
        return record
