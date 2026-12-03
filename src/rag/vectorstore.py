'''
gerencia o armazenamento e recuperação de vetores no ChromaDB de forma persistente e cria o retriever.
'''
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_ollama import OllamaEmbeddings


def build_chroma_retriever(
    documents: list[Document],
    embedding_model: str,
    persist_dir: Path,
    collection_name: str,
    k: int = 4,
    force_reindex: bool = False,
) -> VectorStoreRetriever:
    """Cria ou reutiliza uma coleção persistida no ChromaDB e retorna o retriever."""
    embeddings = OllamaEmbeddings(model=embedding_model)

    if force_reindex and persist_dir.exists():
        shutil.rmtree(persist_dir)

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    if vectorstore._collection.count() == 0 and documents:
        vectorstore.add_documents(documents)

    return vectorstore.as_retriever(search_kwargs={"k": k})
