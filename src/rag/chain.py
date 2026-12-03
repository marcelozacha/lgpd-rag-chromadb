'''
Monta o prompt em português, o LLM gemma4:e4b e a orquestração RAGApplication retornando resposta e contextos recuperados (útil tanto para o app quanto para o RAGAS).
'''

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_ollama import ChatOllama

RAG_PROMPT_TEMPLATE = """Você é um assistente jurídico-técnico especializado na Lei Geral de Proteção de Dados (LGPD - Lei nº 13.709/2018).
Responda à pergunta usando estritamente os trechos fornecidos do contexto.
Se a resposta não estiver clara ou não constar nos trechos, diga apenas que não sabe.
Seja objetivo e responda em até três frases.

Pergunta: {question}
Contexto: {documents}
Resposta:
"""


def build_rag_chain(llm_model: str, temperature: float = 0.0) -> Runnable:
    """Constrói a cadeia Prompt -> ChatOllama (gemma4:e4b) -> StrOutputParser."""
    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["question", "documents"],
    )
    llm = ChatOllama(model=llm_model, temperature=temperature)
    return prompt | llm | StrOutputParser()


@dataclass
class RAGResult:
    """Resultado estruturado da execução do RAG."""

    question: str
    answer: str
    contexts: list[str]


class RAGApplication:
    """Coordena recuperação de documentos e geração de resposta."""

    def __init__(self, retriever: VectorStoreRetriever, rag_chain: Runnable) -> None:
        self._retriever = retriever
        self._rag_chain = rag_chain

    def ask(self, question: str) -> RAGResult:
        """Executa a consulta completa e retorna resposta e contextos."""
        documents: list[Document] = self._retriever.invoke(question)
        contexts = [doc.page_content for doc in documents]
        formatted_context = "\n\n---\n\n".join(contexts)

        answer = self._rag_chain.invoke(
            {
                "question": question,
                "documents": formatted_context,
            }
        )
        return RAGResult(question=question, answer=answer, contexts=contexts)
