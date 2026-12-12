"""CLI script to run Ablation Configurations A-F and output comparison reports."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import get_settings
from app.database.session import SessionLocal, init_db
from app.evaluation.ablation import run_ablation
from app.evaluation.dataset import build_synthetic_eval_dataset, load_gold_dataset
from app.schemas.evaluation import AblationConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Spec Intelligence evaluation & ablations A-F.")
    parser.add_argument("--configs", default="A,B,C,D,E,F", help="Comma-separated ablation configs")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to gold.jsonl (uses synthetic fixture if omitted)")
    parser.add_argument("--out", type=Path, default=Path("data/evaluation/ablation_report.json"))
    args = parser.parse_args()

    settings = get_settings()
    init_db()

    if args.dataset and args.dataset.exists():
        questions = load_gold_dataset(args.dataset)
        dataset_name = args.dataset.name
    else:
        questions = build_synthetic_eval_dataset()
        dataset_name = "synthetic_fixture"

    configs = [AblationConfig(c.strip().upper()) for c in args.configs.split(",") if c.strip()]
    results = []
    with SessionLocal() as db:
        for cfg in configs:
            res = run_ablation(config=cfg, questions=questions, dataset_name=dataset_name, db=db, settings=settings)
            results.append(res.model_dump())
            print(
                f"Config {cfg.value}: Recall@10={res.metrics.recall_at_10:.3f} | "
                f"MRR={res.metrics.mrr:.3f} | Correct={res.metrics.answer_correctness:.3f} | "
                f"Faithful={res.metrics.faithfulness:.3f} | Citation={res.metrics.citation_accuracy:.3f} | "
                f"Refusal={res.metrics.refusal_accuracy:.3f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
