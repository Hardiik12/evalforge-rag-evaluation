from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Retriever(Protocol):
    """
    Common retriever protocol for lexical, dense, and hybrid retrievers.
    Completely independent from FastAPI and SQLAlchemy.
    """

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Execute search query and return top_k ranked chunk dictionaries.
        Each dictionary must include:
          - id: chunk identifier
          - document_id: parent document identifier
          - text: chunk text content
          - score: positive ranking relevance score
        """
        ...
