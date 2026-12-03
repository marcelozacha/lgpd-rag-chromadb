from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Configurações centrais do pipeline RAG sobre a LGPD."""

    lgpd_urls: tuple[str, ...] = (
        "https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm",
    )
    chunk_size: int = 500
    chunk_overlap: int = 50
    max_article_tokens: int = 900
    retriever_k: int = 4

    llm_model: str = "gemma4:e4b"
    embedding_model: str = "nomic-embed-text"
    temperature: float = 0.0

    chroma_persist_dir: Path = Path("./data/chroma_lgpd")
    chroma_collection_name: str = "lgpd_lei_13709_articles"
    chroma_baseline_collection_name: str = "lgpd_lei_13709_fixed"


settings = Settings()
