'''
versão atualizada de src/lgpd_rag/compare_chunking.py incluindo a avaliação do retriever híbrido (BM25 + ChromaDB) ao lado do Chunking Fixo e do Chunking Estrutural (Capítulos/Artigos) nas métricas do RAGAS.

O que foi adicionado
Terceira estratégia avaliada (Híbrido (BM25+Chroma)): Constrói o retriever híbrido sobre os chunks estruturais da LGPD (split_lgpd_by_structure) combinando BM25 lexical e busca vetorial no ChromaDB (structural_vector_retriever).
Reuso do juiz RAGAS (judge_llm e judge_embeddings): Instanciados uma única vez em main() e compartilhados entre as três avaliações para manter o benchmark consistente.
Tabela comparativa em 3 colunas: Exibe lado a lado as médias de faithfulness, answer_relevancy, context_precision, context_recall e answer_correctness para Chunking Fixo, Estrutural Vetorial e Híbrido (BM25+Chroma).


exporta automaticamente na pasta data/eval/:
Resultados por pergunta de cada estratégia em arquivos CSV individuais (ragas_por_pergunta_chunking_fixo.csv, ragas_por_pergunta_estrutural_vetorial.csv e ragas_por_pergunta_hibrido_bm25_chroma.csv).
Tabela consolidada com as médias das métricas das três estratégias (e deltas em relação ao baseline) em data/eval/ragas_consolidado.csv.

Arquivos Gerados em data/eval/
Arquivo	Conteúdo
ragas_por_pergunta_chunking_fixo_chromadb.csv	Pergunta, resposta, ground_truth, contextos e escores RAGAS do baseline fixo.
ragas_por_pergunta_chunking_estrutural_chromadb.csv	Resultados por pergunta com chunking por capítulos/artigos no ChromaDB.
ragas_por_pergunta_retriever_hibrido_bm25_chromadb.csv	Resultados por pergunta combinando BM25 e ChromaDB.
ragas_consolidado.csv	Média de cada métrica para as 3 estratégias e colunas de delta vs. baseline.
'''
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import pandas as pd
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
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
from rag.hybrid_retriever import build_hybrid_retriever
from rag.ingestion import load_documents, split_documents, split_lgpd_by_structure
from rag.vectorstore import build_chroma_retriever

RAGAS_METRICS = [
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
]

METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
]

DEFAULT_EVAL_DIR = Path("./data/eval")


@dataclass
class StrategyEvaluation:
    """Agrupa médias consolidadas e DataFrame detalhado por pergunta."""

    strategy_name: str
    means: dict[str, float]
    per_question_df: pd.DataFrame


def _slugify(name: str) -> str:
    """Gera identificador seguro para nomes de arquivo CSV."""
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in name)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")


def summarize_chunks(name: str, chunks: list[Document]) -> None:
    """Exibe estatísticas estruturais dos chunks gerados."""
    lengths = [len(c.page_content) for c in chunks]
    broken_articles = sum(
        1
        for c in chunks
        if not c.page_content.lstrip("[").startswith(("Art.", "CAP", "Disposições"))
    )
    print(f"\n--- Estatísticas: {name} ---")
    print(f"Total de chunks: {len(chunks)}")
    print(f"Tamanho médio (caracteres): {mean(lengths):.0f}")
    print(f"Menor / Maior chunk (caracteres): {min(lengths)} / {max(lengths)}")
    print(f"Chunks iniciados no meio de parágrafo/inciso: {broken_articles}")


def evaluate_retriever(
    strategy_name: str,
    retriever: BaseRetriever,
    judge_llm: LangchainLLMWrapper,
    judge_embeddings: LangchainEmbeddingsWrapper,
) -> StrategyEvaluation:
    """Executa as perguntas usando o retriever informado e calcula as métricas RAGAS."""
    chain = build_rag_chain(settings.llm_model, settings.temperature)
    app = RAGApplication(retriever=retriever, rag_chain=chain)

    dataset = build_evaluation_dataset(app, LGPD_QA_SAMPLES)
    report = evaluate(
        dataset=dataset,
        metrics=RAGAS_METRICS,
        llm=judge_llm,
        embeddings=judge_embeddings,
    )
    df = report.to_pandas().copy()
    df.insert(0, "strategy", strategy_name)

    available_cols = [col for col in METRIC_NAMES if col in df.columns]
    print(f"\n=== RAGAS: {strategy_name} ===")
    print(df[["question", *available_cols]].to_string(index=False))

    means = {col: float(df[col].mean()) for col in available_cols}
    return StrategyEvaluation(
        strategy_name=strategy_name,
        means=means,
        per_question_df=df,
    )


def build_consolidated_dataframe(results: dict[str, StrategyEvaluation]) -> pd.DataFrame:
    """Monta DataFrame consolidado comparando as estratégias avaliadas."""
    strategy_names = list(results.keys())
    baseline_name = strategy_names[0]
    rows: list[dict[str, object]] = []

    for metric in METRIC_NAMES:
        row: dict[str, object] = {"metric": metric}
        for name in strategy_names:
            row[name] = round(results[name].means.get(metric, 0.0), 4)
        for name in strategy_names[1:]:
            delta = results[name].means.get(metric, 0.0) - results[baseline_name].means.get(
                metric, 0.0
            )
            row[f"delta_{_slugify(name)}_vs_baseline"] = round(delta, 4)
        rows.append(row)

    return pd.DataFrame(rows)


def export_results_to_csv(
    results: dict[str, StrategyEvaluation],
    output_dir: Path = DEFAULT_EVAL_DIR,
) -> None:
    """Salva CSVs por pergunta e CSV consolidado na pasta de avaliação."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for strategy_name, evaluation in results.items():
        per_question_path = output_dir / f"ragas_por_pergunta_{_slugify(strategy_name)}.csv"
        evaluation.per_question_df.to_csv(per_question_path, index=False, encoding="utf-8-sig")

    consolidated_df = build_consolidated_dataframe(results)
    consolidated_path = output_dir / "ragas_consolidado.csv"
    consolidated_df.to_csv(consolidated_path, index=False, encoding="utf-8-sig")

    print(f"\nArquivos CSV salvos em: {output_dir.resolve()}")


def print_comparison_table(results: dict[str, StrategyEvaluation]) -> None:
    """Imprime tabela comparativa consolidada entre todas as estratégias avaliadas."""
    strategy_names = list(results.keys())
    baseline_name = strategy_names[0]

    header = f"{'Métrica':<22} | " + " | ".join(f"{name:>22}" for name in strategy_names)
    print("\n=== Comparativo Consolidado (Média RAGAS) ===")
    print(header)
    print("-" * len(header))

    for metric in METRIC_NAMES:
        row_values = [
            f"{results[name].means.get(metric, 0.0):>22.3f}" for name in strategy_names
        ]
        print(f"{metric:<22} | " + " | ".join(row_values))

    last_name = strategy_names[-1]
    delta = results[last_name].means.get("answer_correctness", 0.0) - results[
        baseline_name
    ].means.get("answer_correctness", 0.0)
    print(
        f"\nVariação de answer_correctness ({last_name} vs. {baseline_name}): {delta:+.3f}"
    )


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

    fixed_retriever = build_chroma_retriever(
        documents=fixed_chunks,
        embedding_model=settings.embedding_model,
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_baseline_collection_name,
        k=settings.retriever_k,
    )
    structural_vector_retriever = build_chroma_retriever(
        documents=structural_chunks,
        embedding_model=settings.embedding_model,
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        k=settings.retriever_k,
    )
    hybrid_retriever = build_hybrid_retriever(
        documents=structural_chunks,
        vector_retriever=structural_vector_retriever,
        k=settings.retriever_k,
    )

    judge_llm = LangchainLLMWrapper(ChatOllama(model=settings.llm_model, temperature=0.0))
    judge_embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model=settings.embedding_model)
    )

    results: dict[str, StrategyEvaluation] = {
        "Chunking Fixo": evaluate_retriever(
            strategy_name="Chunking Fixo (ChromaDB)",
            retriever=fixed_retriever,
            judge_llm=judge_llm,
            judge_embeddings=judge_embeddings,
        ),
        "Estrutural Vetorial": evaluate_retriever(
            strategy_name="Chunking Estrutural (ChromaDB)",
            retriever=structural_vector_retriever,
            judge_llm=judge_llm,
            judge_embeddings=judge_embeddings,
        ),
        "Híbrido (BM25+Chroma)": evaluate_retriever(
            strategy_name="Retriever Híbrido (BM25 + ChromaDB)",
            retriever=hybrid_retriever,
            judge_llm=judge_llm,
            judge_embeddings=judge_embeddings,
        ),
    }

    print_comparison_table(results)
    export_results_to_csv(results, output_dir=DEFAULT_EVAL_DIR)


if __name__ == "__main__":
    main()
