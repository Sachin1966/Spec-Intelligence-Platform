from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.models import EvaluationRunORM
from app.database.session import get_db
from app.evaluation.ablation import run_ablation
from app.evaluation.dataset import build_synthetic_eval_dataset, load_gold_dataset
from app.schemas.evaluation import AblationConfig, AblationRunResult

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/metrics", response_model=List[AblationRunResult])
def get_evaluation_metrics(db: Session = Depends(get_db)) -> List[AblationRunResult]:
    rows = db.scalars(select(EvaluationRunORM).order_by(EvaluationRunORM.created_at.desc())).all()
    return [AblationRunResult.model_validate_json(r.result_json) for r in rows]


@router.post("/run", response_model=AblationRunResult)
def trigger_evaluation_run(
    config: AblationConfig = Query(AblationConfig.F),
    use_synthetic: bool = Query(False),
    db: Session = Depends(get_db),
) -> AblationRunResult:
    settings = get_settings()
    if use_synthetic:
        questions = build_synthetic_eval_dataset()
        dataset_name = "synthetic_fixture"
    else:
        gold_path = settings.evaluation_dir / "gold.jsonl"
        questions = load_gold_dataset(gold_path)
        if not questions:
            raise HTTPException(
                status_code=400,
                detail=f"No evaluation dataset found at {gold_path}. Create gold.jsonl first.",
            )
        dataset_name = "real_corpus_gold"
    return run_ablation(config=config, questions=questions, dataset_name=dataset_name, db=db, settings=settings)
