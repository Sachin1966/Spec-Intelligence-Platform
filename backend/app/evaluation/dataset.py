from __future__ import annotations

from pathlib import Path
from typing import List

from app.schemas.evaluation import GoldEvidenceRef, GoldQuestion


def load_gold_dataset(path: Path) -> List[GoldQuestion]:
    if not path.exists():
        return []
    questions: List[GoldQuestion] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            questions.append(GoldQuestion.model_validate_json(line))
    return questions


def save_gold_dataset(path: Path, questions: List[GoldQuestion]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(q.model_dump_json() + "\n")


def build_synthetic_eval_dataset() -> List[GoldQuestion]:
    """
    Synthetic test dataset (clearly marked is_synthetic=True) for verifying
    metrics and Ablations A-F without fabricating real-specification answers.
    """
    return [
        GoldQuestion(
            question_id="SYNTH_S1",
            question="Which timer does the Source start when waiting for a Request message?",
            category="S",
            content_type="prose",
            author="synthetic_fixture",
            expected_answer="tSenderResponse",
            gold_evidence=[GoldEvidenceRef(doc_id="SYNTH_PD", page=12, section="6.4.1")],
            verifier="automated_test",
            expected_refusal=False,
            is_synthetic=True,
        ),
        GoldQuestion(
            question_id="SYNTH_T1",
            question="What are the min and max values of tSenderResponse in Table 6.8?",
            category="T",
            content_type="table",
            author="synthetic_fixture",
            expected_answer="24 ms min, 30 ms max",
            gold_evidence=[GoldEvidenceRef(doc_id="SYNTH_PD", page=12, section="6.4.1")],
            verifier="automated_test",
            expected_refusal=False,
            is_synthetic=True,
        ),
        GoldQuestion(
            question_id="SYNTH_X1",
            question="Which compliance test checks the Source response time to a Request message against tSenderResponse?",
            category="X",
            content_type="cross_doc",
            author="synthetic_fixture",
            expected_answer="TEST.PD.PROT.SRC.3 checks the Source response time to a Request message against tSenderResponse",
            gold_evidence=[
                GoldEvidenceRef(doc_id="SYNTH_PD_CTS", page=5, section="4.2"),
                GoldEvidenceRef(doc_id="SYNTH_PD", page=12, section="6.4.1"),
            ],
            verifier="automated_test",
            expected_refusal=False,
            is_synthetic=True,
        ),
        GoldQuestion(
            question_id="SYNTH_U1",
            question="What does IEEE 802.11be (Wi-Fi 7) require for multi-link operation?",
            category="U",
            content_type="out_of_corpus",
            author="synthetic_fixture",
            expected_answer="DECLINE",
            gold_evidence=[],
            verifier="automated_test",
            expected_refusal=True,
            is_synthetic=True,
        ),
    ]
