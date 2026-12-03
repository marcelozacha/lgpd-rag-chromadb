'''
combina BM25 (ótimo para correspondência exata de termos legais, números de artigos como Art. 41 ou siglas como ANPD) com o retriever vetorial do ChromaDB via Reciprocal Rank Fusion (RRF) (EnsembleRetriever).
Usa fusão por ranking recíproco (RRF) para combinar correspondência exata de palavras/termos jurídicos (BM25) com similaridade semântica nos embeddings do ChromaDB.

uv add rank-bm25
'''

from collections.abc import Sequence

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStoreRetriever


class ReciprocalRankFusionRetriever(BaseRetriever):
    """Combina múltiplos retrievers via Reciprocal Rank Fusion (RRF)."""

    retrievers: Sequence[BaseRetriever]
    weights: Sequence[float]
    c: int = 60
    k: int = 4

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        scores: dict[str, float] = {}
        doc_by_key: dict[str, Document] = {}

        for retriever, weight in zip(self.retrievers, self.weights):
            docs = retriever.invoke(query)
            for rank, doc in enumerate(docs, start=1):
                key = f"{doc.metadata.get('article', '')}|{doc.metadata.get('part', '')}|{doc.page_content[:120]}"
                doc_by_key.setdefault(key, doc)
                scores[key] = scores.get(key, 0.0) + weight * (1.0 / (self.c + rank))

        ranked_keys = sorted(scores, key=lambda item: scores[item], reverse=True)[: self.k]
        return [doc_by_key[key] for key in ranked_keys]


def build_hybrid_retriever(
    documents: list[Document],
    vector_retriever: VectorStoreRetriever,
    k: int = 4,
    bm25_weight: float = 0.4,
    vector_weight: float = 0.6,
) -> BaseRetriever:
    """Cria retriever híbrido unindo BM25 lexical e busca vetorial do ChromaDB."""
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = k

    if hasattr(vector_retriever, "search_kwargs"):
        vector_retriever.search_kwargs["k"] = k

    try:
        return EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[bm25_weight, vector_weight],
        )
    except Exception:
        return ReciprocalRankFusionRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[bm25_weight, vector_weight],
            k=k,
        )
