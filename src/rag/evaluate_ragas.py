'''
Gera as respostas com o RAGApplication e avalia a qualidade com RAGAS usando gemma4:e4b como juiz e nomic-embed-text para embeddings.
com ground_truth de referência para cada uma das 6 perguntas da LGPD e inclusão das métricas context_recall e answer_correctness junto às métricas.

context_recall: Avalia se o retriever do ChromaDB recuperou os trechos necessários para sustentar as afirmações do ground_truth.
answer_correctness: Combina similaridade factual e semântica entre a answer gerada pelo gemma4:e4b e o ground_truth (exigindo também embeddings, já configurados com nomic-embed-text).
 


'''
from dataclasses import dataclass

from datasets import Dataset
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

from rag.chain import RAGApplication
from rag.config import settings
from rag.main import create_app


@dataclass(frozen=True)
class QASample:
    """Par pergunta e resposta de referência (ground truth) para avaliação."""

    question: str
    ground_truth: str


LGPD_QA_SAMPLES: tuple[QASample, ...] = (
    QASample(
        question="Quais os papéis que existem no tratamento de dados pessoais segundo a LGPD?",
        ground_truth=(
            "Na LGPD (Lei nº 13.709/2018), os principais papéis no tratamento de dados "
            "pessoais são o titular (pessoa natural a quem se referem os dados), o "
            "controlador (a quem competem as decisões referentes ao tratamento de dados "
            "pessoais), o operador (quem realiza o tratamento em nome do controlador) e o "
            "encarregado (pessoa indicada pelo controlador e operador para atuar como "
            "canal de comunicação entre o controlador, os titulares dos dados e a ANPD)."
        ),
    ),
    QASample(
        question="Qual a responsabilidade do encarregado pelo tratamento de dados pessoais?",
        ground_truth=(
            "O encarregado atua como canal de comunicação entre o controlador, os titulares "
            "dos dados e a Autoridade Nacional de Proteção de Dados (ANPD), sendo suas "
            "atribuições aceitar reclamações e comunicações dos titulares, prestar "
            "esclarecimentos e adotar providências, receber comunicações da ANPD e adotar "
            "providências, orientar os funcionários e contratados da entidade a respeito "
            "das práticas a serem tomadas em relação à proteção de dados pessoais e "
            "executar as demais atribuições determinadas pelo controlador ou estabelecidas "
            "em normas complementares."
        ),
    ),
    QASample(
        question="Quais são as hipóteses legais para o tratamento de dados pessoais?",
        ground_truth=(
            "Segundo o art. 7º da LGPD, o tratamento de dados pessoais somente pode ser "
            "realizado em hipóteses como mediante fornecimento de consentimento pelo "
            "titular, cumprimento de obrigação legal ou regulatória pelo controlador, "
            "pela administração pública para execução de políticas públicas, realização "
            "de estudos por órgão de pesquisa, execução de contrato ou procedimentos "
            "preliminares de contrato, exercício regular de direitos, proteção da vida "
            "ou da incolumidade física, tutela da saúde, atendimento aos interesses "
            "legítimos do controlador ou de terceiro e proteção do crédito."
        ),
    ),
    QASample(
        question="Quais direitos o titular dos dados pessoais possui perante o controlador?",
        ground_truth=(
            "Conforme o art. 18 da LGPD, o titular tem direito a obter do controlador "
            "confirmação da existência de tratamento, acesso aos dados, correção de "
            "dados incompletos, inexatos ou desatualizados, anonimização, bloqueio ou "
            "eliminação de dados desnecessários, excessivos ou tratados em desconformidade, "
            "portabilidade a outro fornecedor, eliminação dos dados tratados com "
            "consentimento, informação sobre entidades públicas e privadas com que o "
            "controlador compartilhou dados, informação sobre a possibilidade de não "
            "fornecer consentimento e suas consequências e revogação do consentimento."
        ),
    ),
    QASample(
        question=(
            "Em qual prazo deve ser comunicada à ANPD e ao titular a ocorrência de "
            "incidente de segurança com risco ou dano relevante?"
        ),
        ground_truth=(
            "Pela LGPD (art. 48), o controlador deve comunicar à autoridade nacional e ao "
            "titular a ocorrência de incidente de segurança que possa acarretar risco ou "
            "dano relevante aos titulares em prazo razoável, conforme definido pela ANPD "
            "(que regulamentou o prazo de 3 dias úteis nos termos da Resolução CD/ANPD "
            "nº 15/2024, com prazo em dobro para agentes de pequeno porte)."
        ),
    ),
    QASample(
        question=(
            "Qual é a finalidade e a natureza jurídica da Autoridade Nacional de "
            "Proteção de Dados (ANPD)?"
        ),
        ground_truth=(
            "A ANPD tem por finalidade zelar pela proteção dos dados pessoais, elaborar "
            "diretrizes para a Política Nacional de Proteção de Dados Pessoais e da "
            "Privacidade, fiscalizar e aplicar sanções em caso de tratamento de dados "
            "feito em descumprimento à legislação, nos termos da LGPD."
        ),
    ),
)


def build_evaluation_dataset(
    app: RAGApplication,
    samples: tuple[QASample, ...],
) -> Dataset:
    """Coleta perguntas, respostas geradas, contextos e ground_truth para o RAGAS."""
    rows: list[dict[str, object]] = []

    for sample in samples:
        result = app.ask(sample.question)
        rows.append(
            {
                "question": result.question,
                "answer": result.answer,
                "contexts": result.contexts,
                "ground_truth": sample.ground_truth,
            }
        )

    return Dataset.from_list(rows)


def run_ragas_evaluation() -> None:
    """Executa a avaliação RAGAS completa sobre as respostas do RAG."""
    app = create_app()
    dataset = build_evaluation_dataset(app, LGPD_QA_SAMPLES)

    judge_llm = LangchainLLMWrapper(
        ChatOllama(model=settings.llm_model, temperature=0.0)
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model=settings.embedding_model)
    )

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        answer_correctness,
    ]

    report = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    print("\n=== Resultado RAGAS (LGPD) ===")
    print(report)

    df = report.to_pandas()
    columns = [
        "question",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]
    available_cols = [col for col in columns if col in df.columns]
    print(df[available_cols].to_string(index=False))


if __name__ == "__main__":
    run_ragas_evaluation()
