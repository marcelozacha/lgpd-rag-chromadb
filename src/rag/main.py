'''
Executa o pipeline com as 6 perguntas sobre a LGPD (incluindo as duas solicitadas e mais quatro exemplos).
'''

from rag.chain import RAGApplication, build_rag_chain
from rag.config import settings
from rag.ingestion import load_documents, split_documents
from rag.vectorstore import build_chroma_retriever

LGPD_QUESTIONS: tuple[str, ...] = (
    "Quais os papéis que existem no tratamento de dados pessoais segundo a LGPD?",
    "Qual a responsabilidade do encarregado pelo tratamento de dados pessoais?",
    "Quais são as hipóteses legais para o tratamento de dados pessoais?",
    "Quais direitos o titular dos dados pessoais possui perante o controlador?",
    "Em qual prazo deve ser comunicada à ANPD e ao titular a ocorrência de incidente de segurança com risco ou dano relevante?",
    "Qual é a finalidade e a natureza jurídica da Autoridade Nacional de Proteção de Dados (ANPD)?",
)


def create_app() -> RAGApplication:
    """Inicializa todos os componentes da aplicação RAG."""
    raw_docs = load_documents(settings.lgpd_urls)
    chunks = split_documents(
        documents=raw_docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    retriever = build_chroma_retriever(
        documents=chunks,
        embedding_model=settings.embedding_model,
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        k=settings.retriever_k,
    )
    rag_chain = build_rag_chain(
        llm_model=settings.llm_model,
        temperature=settings.temperature,
    )
    return RAGApplication(retriever=retriever, rag_chain=rag_chain)


def main() -> None:
    app = create_app()
    for idx, question in enumerate(LGPD_QUESTIONS, start=1):
        result = app.ask(question)
        print(f"\n[{idx}] Pergunta: {result.question}")
        print(f"Resposta: {result.answer}")


if __name__ == "__main__":
    main()
