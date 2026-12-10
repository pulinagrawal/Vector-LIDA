"""Scoring helpers shared by the evaluation, baseline and viewer scripts."""
from __future__ import annotations

from gemma_vqa_agent.core.embedders import make_embedder
from gemma_vqa_agent.data.sources import _synthetic_qtype


def contains(box, point) -> bool:
    """Whether normalised ``box`` = ``(x0, y0, x1, y1)`` contains ``point`` = ``(x, y)``."""
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def target_fixations(bounds_seq, sample) -> dict:
    """Target-hit metrics for one episode from the fovea bounds of each of its cycles.

    A fixation is "on target" if its bounds contain the target object's centre.
    Objects are small (radius ≤ 24 px of 512), so even the deepest zoom box
    (1/8 of the image, 64 px) mostly contains the whole object when it contains
    its centre.
    """
    target = sample.meta.get("target") if sample.meta else None
    if not target or not bounds_seq:
        return {"target_seen": None, "target_in_start": None, "target_final": None, "target_box": None}
    on = [b for b in bounds_seq if contains(b, target["center"])]
    return {"target_seen": bool(on), "target_in_start": contains(bounds_seq[0], target["center"]),
            "target_final": contains(bounds_seq[-1], target["center"]),
            "target_box": round(min(b[2] - b[0] for b in on), 4) if on else None}


def question_type(question: str) -> str:
    """``"color"``, ``"shape"`` or ``"other"`` for a synthetic question."""
    return _synthetic_qtype(question)


def sample_qtype(sample) -> str:
    """The sample's question category: ``meta["qtype"]`` if the dataset set one."""
    return (sample.meta or {}).get("qtype") or question_type(sample.question)


def vqa_score(answer: str, sample) -> float | None:
    """Soft VQA accuracy ``min(#humans who gave answer / 3, 1)``, if the sample has human answers."""
    human = (sample.meta or {}).get("answers")
    if not human:
        return None
    a = " ".join(answer.strip().lower().split())
    return min(sum(" ".join(h.strip().lower().split()) == a for h in human) / 3, 1.0)


def make_agent_embedder(args):
    if args.embedder == "ollama":
        return make_embedder("ollama", model=args.ollama_model, cache=args.cache)
    return make_embedder("toy", min_blob_fraction=args.toy_acuity)
