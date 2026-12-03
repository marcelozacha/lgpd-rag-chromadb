# LGPD RAG — Pipeline de Recuperação Jurídica com ChromaDB, Busca Híbrida e Avaliação RAGAS

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?logo=astral&logoColor=white) ![LangChain](https://img.shields.io/badge/Orchestration-LangChain-1C3C3C?logo=langchain&logoColor=white) ![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F00) ![Ollama](https://img.shields.io/badge/Local%20LLM-Ollama%20%7C%20gemma4%3Ae4b-111111) ![RAGAS](https://img.shields.io/badge/Evaluation-RAGAS-4B8BBE) ![BM25 + RRF](https://img.shields.io/badge/Retrieval-BM25%20%2B%20RRF-2E7D32) ![Legal Chunking](https://img.shields.io/badge/Chunking-Legal%20Structure%20\(LGPD\)-0F4C81)

---
> **Desenvolvido por Marcelo Lampe Zacharias**  
> *Engenheiro de Software & Arquiteto de Sistemas | Esp. em Inteligência Artificial Aplicada (UFPR) | Mestrando em Inteligência Computacional (UTFPR)*



## Descrição Geral

Este projeto implementa um sistema **RAG (Retrieval-Augmented Generation)** focado na **Lei Geral de Proteção de Dados (LGPD — Lei nº 13.709/2018)**, utilizando o texto oficial disponibilizado no portal do Planalto (`https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm`), banco vetorial persistente **ChromaDB**, execução local de LLM via **Ollama** (`gemma4:e4b`) e embeddings locais (`nomic-embed-text`), gerenciado com **`uv`**.

Além do fluxo básico de consulta jurídica, o projeto foi projetado para comparar abordagens de recuperação e avaliar a qualidade das respostas com **RAGAS** (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall` e `answer_correctness`), combinando:

* **Chunking estrutural por capítulos, seções e artigos** da lei (preservando incisos e parágrafos no mesmo contexto).
* **Busca híbrida (BM25 + ChromaDB)** para unir correspondência léxica exata (siglas como `ANPD`, expressões legais e numeração de artigos) à similaridade semântica vetorial.
* **Filtragem por metadados (`chapter` e `article`)** no ChromaDB para consultas direcionadas a dispositivos específicos.
* **Exportação de métricas em CSV** na pasta `data/eval/` para análise comparativa entre estratégias.

---

## Arquitetura e Fluxo do Pipeline

```mermaid
flowchart LR
    A["Fonte Oficial LGPD<br/>(planalto.gov.br - Lei 13.709/2018)"] --> B["ingestion.py<br/>Load & Chunking Fixo / Estrutural"]
    B --> C["vectorstore.py<br/>ChromaDB Persistente<br/>(nomic-embed-text)"]
    B --> D["hybrid_retriever.py<br/>BM25 + Vector Retriever<br/>(Reciprocal Rank Fusion)"]
    C --> E["filtered_rag.py<br/>Filtro por chapter / article"]

    C --> F["chain.py<br/>Prompt + ChatOllama (gemma4:e4b)<br/>+ StrOutputParser"]
    D --> F
    E --> F

    F --> G["Respostas LGPD<br/>(main.py / main2.py)"]
    F --> H["Avaliação RAGAS<br/>(evaluate_ragas.py / compare_chunking.py)"]
    H --> I["Relatórios CSV<br/>(data/eval/)"]
```

---

## Estrutura de Arquivos

```text
lgpd-rag-chromadb/
├── pyproject.toml
├── .env.example
├── README.md
├── data/
│   ├── chroma_lgpd/
│   └── eval/
└── src/
    └── lgpd_rag/
        ├── __init__.py
        ├── config.py
        ├── ingestion.py
        ├── vectorstore.py
        ├── chain.py
        ├── hybrid_retriever.py
        ├── filtered_rag.py
        ├── main.py
        ├── main2.py
        ├── evaluate_ragas.py
        ├── benchmark_ragas.py
        ├── compare_chunking.py
        └── compare_chunking_hibrido.py
```

### O que Cada Arquivo Faz

| Arquivo / Diretório | Responsabilidade Resumida |
| :--- | :--- |
| `src/lgpd_rag/config.py` | Centraliza URLs da LGPD, parâmetros de chunking, `retriever_k`, modelos (`gemma4:e4b` e `nomic-embed-text`), `temperature=0.0` e caminhos/coleções do ChromaDB. |
| `src/lgpd_rag/ingestion.py` | Carrega o HTML da LGPD via `WebBaseLoader`, realiza chunking por tamanho fixo (`split_documents`) e chunking estrutural por capítulos, seções e artigos (`split_lgpd_by_structure`). |
| `src/lgpd_rag/vectorstore.py` | Cria, persiste e reutiliza coleções no **ChromaDB** via `langchain-chroma` e `OllamaEmbeddings`, evitando reindexações desnecessárias. |
| `src/lgpd_rag/chain.py` | Define o prompt restrito ao contexto (com limite conciso de até três frases e fallback explícito quando não há resposta no trecho), instancia o `ChatOllama` (`gemma4:e4b`) e orquestra `RAGApplication`. |
| `src/lgpd_rag/hybrid_retriever.py` | Combina busca lexical (`BM25Retriever`) e busca semântica vetorial no ChromaDB usando fusão por ranking recíproco (RRF). |
| `src/lgpd_rag/filtered_rag.py` | Monta filtros `where` por `chapter` e `article` sobre os metadados estruturais da LGPD e executa consultas direcionadas com `FilteredRAGApplication`. |
| `src/lgpd_rag/main.py` | Executa o conjunto de 6 perguntas sobre a LGPD (papéis, encarregado, bases legais, direitos do titular, incidente de segurança e ANPD). |
| `src/lgpd_rag/main2.py` | Executa as 6 perguntas sobre a LGPD utilizando a estratégia de **retriever híbrido** (BM25 + ChromaDB). |
| `src/lgpd_rag/evaluate_ragas.py` | Monta dataset com `question`, `answer`, `contexts` e `ground_truth` para avaliar `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall` e `answer_correctness` com RAGAS. |
| `src/lgpd_rag/benchmark_ragas.py` | Executa rotinas de benchmark e comparação de métricas/configurações com RAGAS. |
| `src/lgpd_rag/compare_chunking.py` | Compara estatísticas de chunks e métricas RAGAS entre chunking fixo, chunking estrutural vetorial e retriever híbrido, exportando CSVs em `data/eval/`. |
| `src/lgpd_rag/compare_chunking_hibrido.py` | Aprofunda a comparação de estratégias de chunking combinadas com recuperação híbrida e exportação de resultados. |
| `data/eval/` | Diretório de saída para os arquivos CSV consolidados e por pergunta gerados nas avaliações RAGAS. |

---

## Técnicas Utilizadas e Por Que Foram Escolhidas

1. **Execução Local com Ollama (`gemma4:e4b` e `nomic-embed-text`)**
   * **Por que usar:** Garante privacidade dos dados, ausência de custo por token em experimentações e `temperature=0.0` para maior determinismo na extração de dispositivos legais.
2. **Persistência em ChromaDB (`langchain-chroma`)**
   * **Por que usar:** Substitui o `SKLearnVectorStore` em memória por um banco vetorial persistente em disco com suporte a coleções nomeadas e filtros por metadados.
3. **Chunking Estrutural Jurídico (`CAPÍTULO`, `Seção`, `Art.`)**
   * **Por que usar:** Em textos normativos, cortes arbitrários por tokens costumam separar o *caput* de um artigo dos seus incisos (`I, II, III...`) ou parágrafos (`§`), reduzindo `context_recall` e misturando dispositivos distintos (como dados pessoais vs. dados sensíveis). Agrupar por artigo e anexar o caminho hierárquico mantém a coerência jurídica.
4. **Busca Híbrida (BM25 + Vetorial)**
   * **Por que usar:** Busca vetorial captura similaridade semântica, enquanto o BM25 reforça termos exatos (ex.: `encarregado`, `ANPD`, `Art. 18`, `Art. 41`). A fusão de rankings equilibra precisão lexical e cobertura semântica.
5. **Avaliação Automatizada com RAGAS + `ground_truth`**
   * **Por que usar:** Permite medir objetivamente se as respostas são fiéis ao contexto recuperado (`faithfulness`), úteis à pergunta (`answer_relevancy`), se os trechos relevantes vêm bem ranqueados (`context_precision`), se o contexto cobre a resposta de referência (`context_recall`) e se a resposta final está factualmente correta (`answer_correctness`).

---

## Setup e Execução com `uv`

### 1. Instalação de Dependências

```bash
uv add langchain langchain-community langchain-core langchain-chroma langchain-ollama chromadb beautifulsoup4 tiktoken ragas datasets python-dotenv
uv add rank-bm25
```

Certifique-se de que o serviço do **Ollama** esteja ativo e que os modelos estejam baixados localmente:

```bash
ollama pull gemma4:e4b
ollama pull nomic-embed-text
```

### 2. Comandos de Execução

```bash
# Rodar as 6 perguntas sobre a LGPD
uv run python -m rag.main

# Rodar a avaliação com RAGAS
uv run python -m rag.evaluate_ragas

# rodar benchmark
uv run python -m rag.benchmark_ragas

# Rodar as 6 perguntas sobre a LGPD Hibrido
uv run python -m rag.main2


# Rodar a avaliação com comparativa de chunk
uv run python -m rag.compare_chunking.py


# Rodar a avaliação com comparativa de chunk hibrido
uv run python -m rag.compare_chunking_hibrido.py

# Rodar com filtro
uv run python -m rag.filtered_rag.py 
troque por rag_main3.py
```
