'''
Este módulo demonstra o uso do RAGApplication com o modelo gemma4:e4b e o retriever híbrido (BM25 + ChromaDB) para responder perguntas sobre a LGPD. Ele também mostra como criar um aplicativo filtrado por capítulo/artigo.
O RAGApplication combina recuperação de contexto e geração de respostas, enquanto o FilteredRAGApplication permite consultas específicas com base em metadados do documento.
Exemplo de uso:

'''

from rag.chain import RAGApplication, build_rag_chain
from rag.config import settings
from rag.filtered_rag import create_filtered_app
from rag.hybrid_retriever import build_hybrid_retriever
from rag.ingestion import load_documents, split_lgpd_by_structure
from rag.vectorstore import build_chroma_retriever

# 1. Pipeline híbrido (BM25 + ChromaDB)
raw_docs = load_documents(settings.lgpd_urls)
chunks = split_lgpd_by_structure(raw_docs, max_article_tokens=settings.max_article_tokens)
vector_retriever = build_chroma_retriever(
    documents=chunks,
    embedding_model=settings.embedding_model,
    persist_dir=settings.chroma_persist_dir,
    collection_name=settings.chroma_collection_name,
    k=settings.retriever_k,
)
hybrid_retriever = build_hybrid_retriever(chunks, vector_retriever, k=settings.retriever_k)
rag_app = RAGApplication(
    retriever=hybrid_retriever,
    rag_chain=build_rag_chain(settings.llm_model, settings.temperature),
)
print(rag_app.ask("Em qual prazo deve ser comunicada à ANPD a ocorrência de incidente de segurança?").answer)

# 2. Pipeline com filtro por capítulo / artigo
filtered_app = create_filtered_app()
print(filtered_app.ask("Quais direitos o titular possui?", article="Art. 18").answer)
