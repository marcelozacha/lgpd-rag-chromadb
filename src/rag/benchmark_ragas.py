'''
executa um grid de combinações de chunk_size (com chunk_overlap proporcional automático) e retriever_k sobre o ChromaDB e o modelo gemma4:e4b, medindo context_recall e answer_correctness no RAGAS e salvando os resultados em CSV/JSON para análise.

Isolamento por experimento: Cada combinação (chunk_size, chunk_overlap, retriever_k) usa uma subpasta e coleção própria no ChromaDB, evitando mistura de chunks de tamanhos diferentes na mesma coleção.
Critério de ordenação: O ranking ordena por mean_score (média entre context_recall e answer_correctness), permitindo identificar rapidamente o equilíbrio entre cobertura do contexto recuperado e precisão factual da resposta.

uv run python -m lgpd_rag.benchmark_ragas
'''

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import pandas as pd
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_correctness, context_recall

from rag.chain import RAGApplication, build_rag_chain
from rag.config import settings
from rag.evaluate_ragas import LGPD_QA_SAMPLES, build_evaluation_dataset
from rag.ingestion import load_documents, split_documents
from rag.vectorstore import build_chroma_retriever


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuração de um experimento no grid de chunking e retrieval."""

    chunk_size: int
    chunk_overlap: int
    retriever_k: int

    @property
    def collection_name(self) -> str:
        return (
            f"{settings.chroma_collection_name}_"
            f"cs{self.chunk_size}_ov{self.chunk_overlap}_k{self.retriever_k}"
        )


def generate_grid(
    chunk_sizes: tuple[int, ...] = (300, 500, 800),
    retriever_ks: tuple[int, ...] = (2, 4, 6),
    overlap_ratio: float = 0.1,
) -> list[BenchmarkConfig]:
    """Gera combinações de chunk_size e retriever_k com overlap proporcional."""
    configs: list[BenchmarkConfig] = []
    for chunk_size, k in product(chunk_sizes, retriever_ks):
        overlap = int(chunk_size * overlap_ratio)
        configs.append(
            BenchmarkConfig(
                chunk_size=chunk_size,
                chunk_overlap=overlap,
                retriever_k=k,
            )
        )
    return configs


def build_app_for_config(
    raw_docs: list,
    bench_cfg: BenchmarkConfig,
    rag_chain,
) -> RAGApplication:
    """Constrói um RAGApplication isolado para uma combinação específica."""
    chunks = split_documents(
        documents=raw_docs,
        chunk_size=bench_cfg.chunk_size,
        chunk_overlap=bench_cfg.chunk_overlap,
    )
    retriever = build_chroma_retriever(
        documents=chunks,
        embedding_model=settings.embedding_model,
        persist_dir=settings.chroma_persist_dir / f"cs{bench_cfg.chunk_size}_ov{bench_cfg.chunk_overlap}",
        collection_name=bench_cfg.collection_name,
        k=bench_cfg.retriever_k,
    )
    return RAGApplication(retriever=retriever, rag_chain=rag_chain)


def run_chunk_k_benchmark(
    chunk_sizes: tuple[int, ...] = (300, 500, 800),
    retriever_ks: tuple[int, ...] = (2, 4, 6),
    output_dir: Path = Path("./data/benchmark"),
) -> pd.DataFrame:
    """Compara chunk_size e retriever_k no ChromaDB usando context_recall e answer_correctness."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_docs = load_documents(settings.lgpd_urls)
    rag_chain = build_rag_chain(
        llm_model=settings.llm_model,
        temperature=settings.temperature,
    )

    judge_llm = LangchainLLMWrapper(
        ChatOllama(model=settings.llm_model, temperature=0.0)
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model=settings.embedding_model)
    )
    metrics = [context_recall, answer_correctness]

    configs = generate_grid(chunk_sizes=chunk_sizes, retriever_ks=retriever_ks)
    summary_rows: list[dict[str, object]] = []
    detail_frames: list[pd.DataFrame] = []

    for idx, bench_cfg in enumerate(configs, start=1):
        print(
            f"\n[{idx}/{len(configs)}] Avaliando chunk_size={bench_cfg.chunk_size}, "
            f"chunk_overlap={bench_cfg.chunk_overlap}, retriever_k={bench_cfg.retriever_k}..."
        )
        app = build_app_for_config(raw_docs, bench_cfg, rag_chain)
        dataset = build_evaluation_dataset(app, LGPD_QA_SAMPLES)

        report = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=judge_llm,
            embeddings=judge_embeddings,
        )

        df_run = report.to_pandas()
        df_run["chunk_size"] = bench_cfg.chunk_size
        df_run["chunk_overlap"] = bench_cfg.chunk_overlap
        df_run["retriever_k"] = bench_cfg.retriever_k
        detail_frames.append(df_run)

        mean_recall = float(df_run["context_recall"].mean())
        mean_correctness = float(df_run["answer_correctness"].mean())
        combined_score = (mean_recall + mean_correctness) / 2.0

        summary_rows.append(
            {
                "chunk_size": bench_cfg.chunk_size,
                "chunk_overlap": bench_cfg.chunk_overlap,
                "retriever_k": bench_cfg.retriever_k,
                "context_recall": round(mean_recall, 4),
                "answer_correctness": round(mean_correctness, 4),
                "mean_score": round(combined_score, 4),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by="mean_score", ascending=False
    ).reset_index(drop=True)

    full_details_df = pd.concat(detail_frames, ignore_index=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    summary_csv = output_dir / f"benchmark_summary_{timestamp}.csv"
    details_json = output_dir / f"benchmark_details_{timestamp}.json"

    summary_df.to_csv(summary_csv, index=False)
    full_details_df.to_json(details_json, orient="records", force_ascii=False, indent=2)

    print("\n=== Ranking de Configurações (ChromaDB + RAGAS) ===")
    print(summary_df.to_string(index=False))
    print(f"\nResumo salvo em: {summary_csv}")
    print(f"Detalhes salvos em: {details_json}")

    return summary_df


if __name__ == "__main__":
    run_chunk_k_benchmark()
