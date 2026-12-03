'''
Carrega e divide documentos em partes menores do HTML para serem utilizados no pipeline RAG.
Mantém split_documents (baseline) e adiciona split_lgpd_by_structure, que preserva capítulos, seções e artigos inteiros.
separa por capítulo, seção e artigo, enriquecendo o metadata de cada chunk com essas informações.
'''
import os
import re
from pathlib import Path

from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

CHAPTER_PATTERN = re.compile(
    r"^(CAP[ÍI]TULO\s+[IVXLCDM]+(?:\s*[-–—]\s*.+)?)$",
    re.IGNORECASE,
)
SECTION_PATTERN = re.compile(
    r"^(Se[çc][ãa]o\s+[IVXLCDM]+(?:\s*[-–—]\s*.+)?)$",
    re.IGNORECASE,
)
ARTICLE_START_PATTERN = re.compile(
    r"^(Art\.\s*\d+[º°o]?(?:-[A-Z])?\.?)",
    re.IGNORECASE,
)

def _build_resilient_loader(url: str, user_agent: str) -> WebBaseLoader:
    """Configura WebBaseLoader com User-Agent de navegador e tentativas em falhas."""
    loader = WebBaseLoader(
        web_paths=(url,),
        header_template={"User-Agent": user_agent},
    )
    retry_strategy = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    loader.session.mount("https://", adapter)
    loader.session.mount("http://", adapter)
    loader.requests_kwargs = {"timeout": 30}
    return loader


def load_documents(
    urls: tuple[str, ...],
    cache_dir: Path = Path("./data/raw"),
) -> list[Document]:
    """Carrega documentos das URLs com User-Agent, retry e cache local de contingência."""
    user_agent = os.getenv("USER_AGENT") or DEFAULT_USER_AGENT
    os.environ.setdefault("USER_AGENT", user_agent)
    cache_dir.mkdir(parents=True, exist_ok=True)

    documents: list[Document] = []
    for idx, url in enumerate(urls):
        cache_file = cache_dir / f"source_{idx}.html"
        try:
            loader = _build_resilient_loader(url=url, user_agent=user_agent)
            loaded = loader.load()
            if loaded and loaded[0].page_content.strip():
                cache_file.write_text(loaded[0].page_content, encoding="utf-8")
            documents.extend(loaded)
        except Exception:
            if cache_file.exists():
                cached_text = cache_file.read_text(encoding="utf-8")
                documents.append(
                    Document(page_content=cached_text, metadata={"source": url, "cache": True})
                )
            else:
                raise
    return documents

'''
def load_documents(urls: tuple[str, ...]) -> list[Document]:
    """Carrega documentos HTML das URLs informadas em uma lista plana."""
    documents: list[Document] = []
    for url in urls:
        loader = WebBaseLoader(web_paths=(url,))
        documents.extend(loader.load())
    return documents
'''

def _normalize_legal_text(raw_text: str) -> list[str]:
    """Limpa espaços excedentes e linhas vazias preservando quebras de estrutura."""
    cleaned_lines: list[str] = []
    for line in raw_text.splitlines():
        normalized = re.sub(r"\s+", " ", line).strip()
        if normalized:
            cleaned_lines.append(normalized)
    return cleaned_lines


def split_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Estratégia baseline: divide documentos por tamanho fixo de tokens."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def split_lgpd_by_structure(
    documents: list[Document],
    max_article_tokens: int = 900,
    chunk_overlap: int = 80,
) -> list[Document]:
    """Divide a LGPD respeitando Capítulos, Seções e Artigos completos."""
    fallback_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=max_article_tokens,
        chunk_overlap=chunk_overlap,
        separators=["\n§", "\nI -", "\nII -", "\n", " "],
    )

    structured_chunks: list[Document] = []

    for doc in documents:
        lines = _normalize_legal_text(doc.page_content)
        source = doc.metadata.get("source", "")

        current_chapter = "Disposições Preliminares"
        current_section = ""
        current_article = "Preâmbulo"
        buffer: list[str] = []

        def flush_article() -> None:
            if not buffer:
                return

            body = "\n".join(buffer).strip()
            hierarchy_parts = [current_chapter]
            if current_section:
                hierarchy_parts.append(current_section)
            hierarchy_header = " | ".join(hierarchy_parts)

            enriched_text = f"[{hierarchy_header}]\n{body}"
            base_metadata = {
                "source": source,
                "chapter": current_chapter,
                "section": current_section,
                "article": current_article,
                "chunking_strategy": "legal_structure",
            }

            sub_docs = fallback_splitter.create_documents(
                texts=[enriched_text],
                metadatas=[base_metadata],
            )

            for part_idx, sub_doc in enumerate(sub_docs, start=1):
                if len(sub_docs) > 1 and part_idx > 1:
                    sub_doc.page_content = (
                        f"[{hierarchy_header} - {current_article} (cont. {part_idx}/{len(sub_docs)})]\n"
                        f"{sub_doc.page_content}"
                    )
                sub_doc.metadata["part"] = part_idx
                sub_doc.metadata["total_parts"] = len(sub_docs)
                structured_chunks.append(sub_doc)

        for idx, line in enumerate(lines):
            if CHAPTER_PATTERN.match(line):
                flush_article()
                buffer.clear()
                next_line = lines[idx + 1] if idx + 1 < len(lines) else ""
                if next_line and not ARTICLE_START_PATTERN.match(next_line) and next_line.isupper():
                    current_chapter = f"{line} - {next_line}"
                else:
                    current_chapter = line
                current_section = ""
                continue

            if SECTION_PATTERN.match(line):
                flush_article()
                buffer.clear()
                current_section = line
                continue

            article_match = ARTICLE_START_PATTERN.match(line)
            if article_match:
                flush_article()
                buffer = [line]
                current_article = article_match.group(1).rstrip(".")
                continue

            buffer.append(line)

        flush_article()

    return structured_chunks
