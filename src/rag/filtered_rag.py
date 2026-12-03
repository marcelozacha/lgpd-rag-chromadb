'''
adiciona filtragem por metadados (chapter e article) no ChromaDB e uma FilteredRAGApplication que aplica os filtros quando informados.

Constrói o filtro where compatível com o ChromaDB a partir dos metadados gerados por split_lgpd_by_structure (chapter e article) e executa a cadeia RAG filtrada.
'''

from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.runnables import Runnable
from langchain_ollama import OllamaEmbeddings

from rag.chain import RAGResult, build_rag_chain
from rag.config import settings
from rag.ingestion import load_documents, split_lgpd_by_structure


def build_chroma_where_filter(
    chapter: str | None = None,
    article: str | None = None,
) -> dict[str, Any] | None:
    """Monta o dicionário `where` do ChromaDB para capítulo e/ou artigo."""
    conditions: list[dict[str, Any]] = []

    if chapter:
        conditions.append({"chapter": chapter})

    if article:
        normalized_article = article.strip().rstrip(".")
        if not normalized_article.lower().startswith("art"):
            normalized_article = f"Art. {normalized_article}"
        conditions.append({"article": normalized_article})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


class FilteredRAGApplication:
    """Executa consultas RAG no ChromaDB filtrando por capítulo e/ou artigo."""

    def __init__(
        self,
        vectorstore: Chroma,
        rag_chain: Runnable,
        k: int = 4,
    ) -> None:
        self._vectorstore = vectorstore
        self._rag_chain = rag_chain
        self._k = k

    def ask(
        self,
        question: str,
        chapter: str | None = None,
        article: str | None = None,
    ) -> RAGResult:
        """Recupera trechos filtrados por metadados e gera a resposta com o LLM."""
        where_filter = build_chroma_where_filter(chapter=chapter, article=article)
        search_kwargs: dict[str, Any] = {"k": self._k}
        if where_filter is not None:
            search_kwargs["filter"] = where_filter

        documents: list[Document] = self._vectorstore.similarity_search(
            query=question,
            **search_kwargs,
        )
        contexts = [doc.page_content for doc in documents]
        formatted_context = "\n\n---\n\n".join(contexts)

        answer = self._rag_chain.invoke(
            {
                "question": question,
                "documents": formatted_context,
            }
        )
        return RAGResult(question=question, answer=answer, contexts=contexts)


def create_filtered_app(
    persist_dir: Path = settings.chroma_persist_dir,
    collection_name: str = settings.chroma_collection_name,
    embedding_model: str = settings.embedding_model,
    llm_model: str = settings.llm_model,
    temperature: float = settings.temperature,
    k: int = settings.retriever_k,
) -> FilteredRAGApplication:
    """Carrega a coleção estruturada do ChromaDB (ou indexa se ainda vazia)."""
    embeddings = OllamaEmbeddings(model=embedding_model)
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    if vectorstore._collection.count() == 0:
        raw_docs = load_documents(settings.lgpd_urls)
        chunks = split_lgpd_by_structure(
            documents=raw_docs,
            max_article_tokens=settings.max_article_tokens,
        )
        if chunks:
            vectorstore.add_documents(chunks)

    rag_chain = build_rag_chain(llm_model=llm_model, temperature=temperature)
    return FilteredRAGApplication(vectorstore=vectorstore, rag_chain=rag_chain, k=k)


def demo() -> None:
    app = create_filtered_app()

    # Exemplo filtrando por artigo específico (encarregado -> Art. 41)
    res_art = app.ask(
        question="Qual a responsabilidade do encarregado pelo tratamento de dados pessoais?",
        article="Art. 41",
    )
    print("\n=== Filtro por Artigo (Art. 41) ===")
    print("Pergunta:", res_art.question)
    print("Resposta:", res_art.answer)

    # Exemplo filtrando por capítulo
    res_cap = app.ask(
        question="Quais são os agentes de tratamento de dados pessoais?",
        chapter="CAPÍTULO III - DO AGENTE DE TRATAMENTO DE DADOS PESSOAIS",
    )
    print("\n=== Filtro por Capítulo ===")
    print("Pergunta:", res_cap.question)
    print("Resposta:", res_cap.answer)


if __name__ == "__main__":
    demo()
