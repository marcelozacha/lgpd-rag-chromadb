'''
Compara diferentes estratégias de chunking para otimizar o desempenho do pipeline RAG.
Indexar estratégias em coleções separadas no ChromaDB e comparar estatísticas dos chunks e resultados no RAGAS.

uv run python -m lgpd_rag.compare_chunking
'''

from statistics import mean

from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from rag.chain import RAGApplication, build_rag_chain
from rag.config import settings
from rag.evaluate_ragas import LGPD_QA_SAMPLES, build_evaluation_dataset
from rag.ingestion import load_documents, split_documents, split_lgpd_by_structure
from rag.vectorstore import build_chroma_retriever


def summarize_chunks(name: str, chunks: list[Document]) -> None:
    """Exibe estatísticas estruturais dos chunks gerados."""
    lengths = [len(c.page_content) for c in chunks]
    broken_articles = sum(
        1 for c in chunks if not c.page_content.lstrip("[").startswith(("Art.", "CAP", "Disposições"))
    )
    print(f"\n--- Estatísticas: {name} ---")
    print(f"Total de chunks: {len(chunks)}")
    print(f"Tamanho médio (caracteres): {mean(lengths):.0f}")
    print(f"Menor / Maior chunk (caracteres): {min(lengths)} / {max(lengths)}")
    print(f"Chunks iniciados no meio de parágrafo/inciso: {broken_articles}")


def evaluate_strategy(
    strategy_name: str,
    chunks: list[Document],
    collection_name: str,
) -> dict[str, float]:
    """Indexa no ChromaDB, executa as perguntas e calcula as métricas RAGAS."""
    retriever = build_chroma_retriever(
        documents=chunks,
        embedding_model=settings.embedding_model,
        persist_dir=settings.chroma_persist_dir,
        collection_name=collection_name,
        k=settings.retriever_k,
    )
    chain = build_rag_chain(settings.llm_model, settings.temperature)
    app = RAGApplication(retriever=retriever, rag_chain=chain)

    dataset = build_evaluation_dataset(app, LGPD_QA_SAMPLES)
    judge_llm = LangchainLLMWrapper(ChatOllama(model=settings.llm_model, temperature=0.0))
    judge_embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=settings.embedding_model))

    report = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
            answer_correctness,
        ],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )
    df = report.to_pandas()
    metric_cols = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]
    print(f"\n=== RAGAS: {strategy_name} ===")
    print(df[["question", *metric_cols]].to_string(index=False))

    return {col: float(df[col].mean()) for col in metric_cols}


def main() -> None:
    raw_docs = load_documents(settings.lgpd_urls)

    fixed_chunks = split_documents(
        documents=raw_docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    structural_chunks = split_lgpd_by_structure(
        documents=raw_docs,
        max_article_tokens=settings.max_article_tokens,
    )

    summarize_chunks("Chunking Fixo (500 tokens)", fixed_chunks)
    summarize_chunks("Chunking Estrutural (Capítulos/Artigos)", structural_chunks)

    fixed_scores = evaluate_strategy(
        strategy_name="Chunking Fixo",
        chunks=fixed_chunks,
        collection_name=settings.chroma_baseline_collection_name,
    )
    structural_scores = evaluate_strategy(
        strategy_name="Chunking Estrutural LGPD",
        chunks=structural_chunks,
        collection_name=settings.chroma_collection_name,
    )

    print("\n=== Comparativo Consolidado (Média RAGAS) ===")
    print(f"{'Métrica':<22} | {'Fixo':>8} | {'Estrutural':>10} | {'Delta':>8}")
    print("-" * 56)
    for metric in fixed_scores:
        base = fixed_scores[metric]
        curr = structural_scores[metric]
        delta = curr - base
        print(f"{metric:<22} | {base:>8.3f} | {curr:>10.3f} | {delta:>+8.3f}")


if __name__ == "__main__":
    main()
