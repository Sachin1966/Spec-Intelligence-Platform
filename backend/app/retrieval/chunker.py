from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, List, Optional

from app.schemas.elements import DocumentElement, ElementType
from app.schemas.retrieval import ChunkRecord


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def build_hierarchical_chunks(
    elements: List[DocumentElement],
    max_paragraph_words: int = 220,
) -> List[ChunkRecord]:
    """
    Build parent-child chunks from typed DocumentElements:
    - Filters out repeated HEADER/FOOTER boilerplate.
    - Groups elements under their active section_number/section_title into a parent section chunk.
    - Keeps TABLE and FIGURE elements atomic (never split).
    - Splits only overly long PARAGRAPH blocks while preserving section & page provenance.
    """
    filtered = [
        e for e in elements if e.element_type not in {ElementType.HEADER, ElementType.FOOTER} and e.text.strip()
    ]
    if not filtered:
        return []

    chunks: List[ChunkRecord] = []
    # Group by (doc_id, document_revision, section_key)
    section_groups: Dict[str, List[DocumentElement]] = {}
    section_order: List[str] = []

    for elem in filtered:
        sec_key = f"{elem.doc_id}|{elem.document_revision}|{elem.section_number or 'root'}"
        if sec_key not in section_groups:
            section_groups[sec_key] = []
            section_order.append(sec_key)
        section_groups[sec_key].append(elem)

    for sec_key in section_order:
        grp = section_groups[sec_key]
        first = grp[0]
        sec_num = first.section_number
        sec_title = first.section_title
        hierarchy = [p for p in (sec_num, sec_title) if p]

        parent_id = f"{first.doc_id}_sec_{sec_num or 'root'}_{uuid.uuid4().hex[:6]}"
        parent_text = "\n\n".join(e.text.strip() for e in grp)
        child_ids: List[str] = []
        child_chunks: List[ChunkRecord] = []

        for elem in grp:
            if elem.element_type in {ElementType.TABLE, ElementType.FIGURE}:
                # Atomic table/figure chunk
                cid = f"{first.doc_id}_chk_{uuid.uuid4().hex[:8]}"
                child_ids.append(cid)
                child_chunks.append(
                    ChunkRecord(
                        chunk_id=cid,
                        doc_id=elem.doc_id,
                        document_revision=elem.document_revision,
                        section_number=sec_num,
                        section_title=sec_title,
                        section_hierarchy=hierarchy,
                        page=elem.page,
                        end_page=int(elem.metadata.get("end_page", elem.page)),
                        element_type=elem.element_type,
                        element_ids=[elem.element_id],
                        parent_chunk_id=parent_id,
                        bbox=elem.bbox,
                        text=elem.text.strip(),
                        token_count=_estimate_tokens(elem.text),
                        metadata=dict(elem.metadata),
                    )
                )
            elif elem.element_type == ElementType.HEADING:
                continue
            else:
                words = elem.text.strip().split()
                if len(words) <= max_paragraph_words:
                    cid = f"{first.doc_id}_chk_{uuid.uuid4().hex[:8]}"
                    child_ids.append(cid)
                    child_chunks.append(
                        ChunkRecord(
                            chunk_id=cid,
                            doc_id=elem.doc_id,
                            document_revision=elem.document_revision,
                            section_number=sec_num,
                            section_title=sec_title,
                            section_hierarchy=hierarchy,
                            page=elem.page,
                            element_type=elem.element_type,
                            element_ids=[elem.element_id],
                            parent_chunk_id=parent_id,
                            bbox=elem.bbox,
                            text=elem.text.strip(),
                            token_count=len(words),
                            metadata=dict(elem.metadata),
                        )
                    )
                else:
                    # Sliding window over words with 30-word overlap
                    step = max(50, max_paragraph_words - 30)
                    for start in range(0, len(words), step):
                        sub_words = words[start : start + max_paragraph_words]
                        if not sub_words:
                            break
                        cid = f"{first.doc_id}_chk_{uuid.uuid4().hex[:8]}"
                        child_ids.append(cid)
                        sub_text = " ".join(sub_words)
                        child_chunks.append(
                            ChunkRecord(
                                chunk_id=cid,
                                doc_id=elem.doc_id,
                                document_revision=elem.document_revision,
                                section_number=sec_num,
                                section_title=sec_title,
                                section_hierarchy=hierarchy,
                                page=elem.page,
                                element_type=elem.element_type,
                                element_ids=[elem.element_id],
                                parent_chunk_id=parent_id,
                                bbox=elem.bbox,
                                text=sub_text,
                                token_count=len(sub_words),
                                metadata=dict(elem.metadata),
                            )
                        )

        parent_chunk = ChunkRecord(
            chunk_id=parent_id,
            doc_id=first.doc_id,
            document_revision=first.document_revision,
            section_number=sec_num,
            section_title=sec_title,
            section_hierarchy=hierarchy,
            page=first.page,
            end_page=max(e.page for e in grp),
            element_type=ElementType.HEADING,
            element_ids=[e.element_id for e in grp],
            child_chunk_ids=child_ids,
            text=parent_text,
            token_count=_estimate_tokens(parent_text),
            metadata={"is_parent_section": True},
        )
        chunks.append(parent_chunk)
        chunks.extend(child_chunks)

    return chunks


def save_chunks_jsonl(path: Path, chunks: List[ChunkRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chk in chunks:
            f.write(chk.model_dump_json() + "\n")


def load_chunks_jsonl(path: Path) -> List[ChunkRecord]:
    if not path.exists():
        return []
    out: List[ChunkRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(ChunkRecord.model_validate_json(line))
    return out
