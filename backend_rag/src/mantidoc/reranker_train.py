"""Fine-tuning ciblé du reranker multilingue et évaluation MLflow (nDCG@5, MRR@10)."""
from __future__ import annotations

import gc
import json
import math
import shutil
from pathlib import Path

import mlflow
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader

from src.core.config import BACKEND_ROOT, settings

DATA_DIR = BACKEND_ROOT / "data" / "mantidoc" / "reranker_dataset"


def _resolve_output_dir() -> Path:
    out = Path(settings.RERANKER_OUTPUT_DIR)
    return out if out.is_absolute() else (BACKEND_ROOT / out)


def compute_ranking_metrics(model: CrossEncoder, eval_queries: list[dict]) -> dict[str, float]:
    """Calcule nDCG@5 et MRR@10 sur un ensemble de test séparé."""
    mrr_total = 0.0
    ndcg_total = 0.0

    for item in eval_queries:
        query = item["query"]
        positives = set(item["positives"])
        candidates = item["candidates"]
        scores = model.predict([(query, c) for c in candidates])
        ranked = [c for c, _ in sorted(zip(candidates, scores), key=lambda x: -x[1])]

        # MRR@10
        rr = 0.0
        for rank, doc in enumerate(ranked[:10], 1):
            if doc in positives:
                rr = 1.0 / rank
                break
        mrr_total += rr

        # nDCG@5
        dcg = sum(
            (1.0 / math.log2(rank + 1)) for rank, doc in enumerate(ranked[:5], 1) if doc in positives
        )
        ideal_hits = min(len(positives), 5)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        ndcg_total += (dcg / idcg) if idcg > 0 else 0.0

    n = max(len(eval_queries), 1)
    return {"nDCG_at_5": round(ndcg_total / n, 4), "MRR_at_10": round(mrr_total / n, 4)}


def train_and_evaluate(epochs: int = 2, batch_size: int = 8) -> None:
    """Entraîne le cross-encoder sur CPU et journalise la comparaison avant/après dans MLflow."""
    train_file = DATA_DIR / "train_triplets.jsonl"
    test_file = DATA_DIR / "test_eval.json"
    output_model_dir = _resolve_output_dir()

    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            f"Placez 'train_triplets.jsonl' (800-1500 triplets) et 'test_eval.json' dans {DATA_DIR}"
        )

    train_examples: list[InputExample] = []
    with train_file.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            train_examples.append(InputExample(texts=[row["query"], row["positive"]], label=1.0))
            train_examples.append(InputExample(texts=[row["query"], row["hard_negative"]], label=0.0))

    eval_queries = json.loads(test_file.read_text(encoding="utf-8"))

    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run(run_name="mmarco-mMiniLMv2-SAN"):
        mlflow.log_params({
            "base_model": settings.RERANKER_BASE_MODEL,
            "train_pairs": len(train_examples),
            "epochs": epochs,
            "batch_size": batch_size,
        })

        # 1. Évaluation avant adaptation (Reranker d'origine)
        base_model = CrossEncoder(settings.RERANKER_BASE_MODEL, num_labels=1, device="cpu")
        baseline_metrics = compute_ranking_metrics(base_model, eval_queries)
        mlflow.log_metrics({f"baseline_{k}": v for k, v in baseline_metrics.items()})

        # 2. Fine-tuning ciblé sur CPU
        train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
        base_model.fit(
            train_dataloader=train_dataloader,
            epochs=epochs,
            warmup_steps=max(10, len(train_dataloader) // 10),
            show_progress_bar=True,
        )

        # 3. Sauvegarde sécurisée sous Windows (évite os error 1224 sur safetensors)
        gc.collect()
        if output_model_dir.exists():
            shutil.rmtree(output_model_dir, ignore_errors=True)
        output_model_dir.mkdir(parents=True, exist_ok=True)
        base_model.save(str(output_model_dir), safe_serialization=False)

        tuned_model = CrossEncoder(str(output_model_dir), device="cpu")
        tuned_metrics = compute_ranking_metrics(tuned_model, eval_queries)
        mlflow.log_metrics({f"finetuned_{k}": v for k, v in tuned_metrics.items()})

        print(f"Baseline : {baseline_metrics} | Fine-tuned : {tuned_metrics}")


if __name__ == "__main__":
    train_and_evaluate()
