"""Optional RAGAS metrics. Judge calls stay outside pipeline timing and usage."""

import asyncio
import math
import os

from evaluation.metrics import Answer

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def ragas_judge(model: str):
    from openai import AsyncOpenAI

    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    async def score(case: dict, answer: Answer) -> tuple[dict, list[str]]:
        question = {"user_input": case["question"]}
        response = {"response": answer.report}
        context = {"retrieved_contexts": answer.contexts}
        reference = {"reference": case["reference"]}
        inputs = {
            "faithfulness": {**question, **response, **context},
            "answer_relevancy": {**question, **response},
            "context_precision": {**question, **reference, **context},
            "context_recall": {**question, **context, **reference},
        }
        scores = dict.fromkeys(METRICS)
        notes = []
        async with AsyncOpenAI(timeout=30, max_retries=1) as client:
            llm = llm_factory(model=model, client=client, max_tokens=4096)
            embeddings = OpenAIEmbeddings(
                client=client, model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            )
            metrics = {
                "faithfulness": Faithfulness(llm=llm),
                "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
                "context_precision": ContextPrecision(llm=llm),
                "context_recall": ContextRecall(llm=llm),
            }
            for name, metric in metrics.items():
                if name != "answer_relevancy" and not answer.contexts:
                    notes.append(f"{name} unavailable: no writer context.")
                    continue
                try:
                    value = float((await metric.ascore(**inputs[name])).value)
                    if math.isfinite(value):
                        scores[name] = value
                    else:
                        notes.append(f"{name} unavailable: non-finite score.")
                except Exception as error:
                    notes.append(f"{name} unavailable: {type(error).__name__}.")
        return scores, notes

    def judge(case: dict, answer: Answer) -> tuple[dict, list[str]]:
        return asyncio.run(score(case, answer))

    return judge
