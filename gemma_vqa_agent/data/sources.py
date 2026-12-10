"""Pluggable datasets for training and evaluating the VQA agent.

Every dataset is a function registered under a name with :func:`register`::

    @register("mydata")
    def load_mydata(role: str, n: int, seed: int, opts: argparse.Namespace) -> list[VQASample]:
        ...

* ``role`` is ``"train"`` or ``"test"``. A dataset must keep the two disjoint.
* ``n`` is the number of samples wanted. Return fewer only if the data runs out.
* ``seed`` is the evaluation seed. Datasets may use it to pick *which* samples to
  return (synthetic scenes do), or ignore it.
* ``opts`` holds the parsed command-line options, including those the dataset
  added with :func:`add_dataset_args`.

The agent is multiple-choice. Each :class:`~gemma_vqa_agent.core.environment.VQASample`
needs ``choices`` that contain ``answer``. Two optional ``meta`` keys are used
by :mod:`gemma_vqa_agent.eval.evaluate`:

* ``meta["qtype"]``: the question category for per-type accuracy;
* ``meta["answers"]``: all human answers, for the soft VQA accuracy
  ``min(#annotators who gave the chosen answer / 3, 1)``.

Built-in datasets:

``synthetic``
    Procedurally generated coloured-shape scenes
    (:func:`~gemma_vqa_agent.core.environment.synthetic_samples`).
``json``
    Your own images, in the format of
    :func:`~gemma_vqa_agent.core.environment.load_json_samples` (``--data`` and,
    optionally, ``--test-data``).
``textvqa``
    TextVQA (questions that need reading text in the image), from the Hugging
    Face Hub (``lmms-lab/textvqa``). It is turned into a multiple-choice task;
    see :func:`load_textvqa`.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from gemma_vqa_agent.core.environment import VQASample
from gemma_vqa_agent.data.synthetic import synthetic_samples

Loader = Callable[[str, int, int, argparse.Namespace], list[VQASample]]
DATASETS: dict[str, Loader] = {}

#: Test scenes of the synthetic dataset use ``seed + TEST_SEED_OFFSET``, so they never overlap training scenes.
TEST_SEED_OFFSET = 10_000


def load_json_samples(path: str | Path) -> list[VQASample]:
    """Load samples from a JSON file.

    Expected format::

        [{"image": "img/cat.jpg", "question": "What animal is this?",
          "choices": ["cat", "dog"], "answer": "cat"}, ...]

    ``answer`` is optional. Relative image paths are resolved against the
    JSON file's directory.

    Args:
        path: Path to the JSON file.

    Returns:
        The loaded samples, images converted to RGB.
    """
    path = Path(path)
    rows = json.loads(path.read_text())
    samples = []
    for row in rows:
        img_path = Path(row["image"])
        if not img_path.is_absolute():
            img_path = path.parent / img_path
        samples.append(VQASample(Image.open(img_path).convert("RGB"), row["question"],
                                 list(row["choices"]), row.get("answer")))
    return samples


def register(name: str) -> Callable[[Loader], Loader]:
    """Decorator that registers a dataset loader under ``name``."""
    def deco(fn: Loader) -> Loader:
        DATASETS[name] = fn
        return fn
    return deco


def load_samples(name: str, role: str, n: int, seed: int, opts: argparse.Namespace) -> list[VQASample]:
    """Load ``n`` samples of ``role`` (``"train"`` / ``"test"``) from dataset ``name``."""
    if n <= 0:
        return []
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    return DATASETS[name](role, n, seed, opts)


def add_dataset_args(ap: argparse.ArgumentParser) -> None:
    """Add ``--dataset`` and every built-in dataset's options to ``ap``."""
    ap.add_argument("--dataset", default="synthetic", choices=sorted(DATASETS))
    g = ap.add_argument_group("json dataset")
    g.add_argument("--data", type=Path, help="JSON file of samples (training, or both if --test-data is not given)")
    g.add_argument("--test-data", type=Path, help="JSON file of test samples")
    g = ap.add_argument_group("textvqa dataset")
    g.add_argument("--n-choices", type=int, default=4, help="answer choices per question (answer + distractors)")
    g.add_argument("--distractors", default="mixed", choices=["ocr", "answers", "mixed"],
                   help="where wrong choices come from: other OCR tokens in the same image (hard: the agent "
                        "must read the right word), answers to other questions (easy), or half of each")
    g.add_argument("--keep-unanswerable", action="store_true",
                   help="keep questions whose majority answer is 'unanswerable'")
    g.add_argument("--test-offset", type=int, default=0, help="first validation sample used for testing")
    g.add_argument("--textvqa-cache", type=Path, default=Path.home() / ".cache" / "gemma_vqa_agent" / "textvqa",
                   help="where downloaded samples are kept, so later runs need no network")


# ---------------------------------------------------------------------------
# synthetic / json
# ---------------------------------------------------------------------------

def _synthetic_qtype(question: str) -> str:
    q = question.lower()
    return "color" if q.startswith("what color") else "shape" if q.startswith("what shape") else "other"


@register("synthetic")
def load_synthetic(role: str, n: int, seed: int, opts: argparse.Namespace) -> list[VQASample]:
    """Coloured-shape scenes; test scenes come from ``seed + TEST_SEED_OFFSET``."""
    samples = synthetic_samples(n, seed=seed + (TEST_SEED_OFFSET if role == "test" else 0))
    for s in samples:
        s.meta["qtype"] = _synthetic_qtype(s.question)
    return samples


@register("json")
def load_json(role: str, n: int, seed: int, opts: argparse.Namespace) -> list[VQASample]:
    """Samples from ``--data`` / ``--test-data``.

    Without ``--test-data``, ``--data`` is shuffled with ``seed`` and split: the
    test set is taken from the front and the training set from the rest.
    """
    if opts.data is None:
        raise ValueError("--dataset json needs --data PATH")
    if opts.test_data is not None:
        return load_json_samples(opts.test_data if role == "test" else opts.data)[:n]
    samples = load_json_samples(opts.data)
    random.Random(seed).shuffle(samples)
    n_test = min(opts.test, len(samples))
    return samples[:n_test][:n] if role == "test" else samples[n_test:][:n]


# ---------------------------------------------------------------------------
# TextVQA
# ---------------------------------------------------------------------------

TEXTVQA_HUB = "lmms-lab/textvqa"


def _norm(s: str) -> str:
    return " ".join(s.strip().lower().split())


def _fetch_textvqa(split: str, start: int, n: int, cache: Path) -> list[tuple[dict, Path]]:
    """Rows ``start .. start+n-1`` of a TextVQA split, as ``(metadata, image path)``.

    Rows already in ``cache`` are read from disk. Missing ones are streamed
    from the Hub (only as far as needed) and written to the cache.
    """
    d = cache / split
    d.mkdir(parents=True, exist_ok=True)
    wanted = range(start, start + n)
    missing = [i for i in wanted if not (d / f"{i:06d}.json").exists()]
    if missing:
        from datasets import load_dataset  # lazy: slow import, only needed when downloading

        first = missing[0]
        print(f"  downloading TextVQA {split}[{first}:{start + n}] (cached in {d})", flush=True)
        ds = load_dataset(TEXTVQA_HUB, split=split, streaming=True).skip(first).take(start + n - first)
        for i, row in enumerate(ds, start=first):
            if (d / f"{i:06d}.json").exists():
                continue
            row["image"].convert("RGB").save(d / f"{i:06d}.jpg", quality=95)
            meta = {k: v for k, v in row.items() if k != "image"}
            (d / f"{i:06d}.json").write_text(json.dumps(meta))
    out = []
    for i in wanted:
        p = d / f"{i:06d}.json"
        if p.exists():
            out.append((json.loads(p.read_text()), d / f"{i:06d}.jpg"))
    return out


def _majority(answers: list[str]) -> str:
    """Most common normalised answer; ties go to the one given first."""
    counts = Counter(_norm(a) for a in answers)
    return max(counts, key=lambda a: (counts[a], -[_norm(x) for x in answers].index(a)))


def textvqa_choices(answer: str, human: list[str], ocr: list[str], pool: list[str], n_choices: int,
                    mode: str, rng: random.Random) -> list[str]:
    """Build a shuffled multiple-choice list: ``answer`` plus ``n_choices - 1`` distractors.

    A distractor is never one of the ``human`` answers (it would be partly
    correct). OCR distractors are the image's own words, so they look as
    plausible as the answer and only reading tells them apart. ``pool``
    distractors (answers to other questions) are often of the wrong kind
    (a number for a brand question), so they are easier. If one source runs out,
    the other fills in.
    """
    taboo = {_norm(a) for a in human}
    ocr_c = list(dict.fromkeys(t for t in (_norm(o) for o in ocr) if len(t) > 1 and t not in taboo))
    pool_c = [a for a in dict.fromkeys(pool) if a not in taboo]
    rng.shuffle(ocr_c)
    rng.shuffle(pool_c)
    k = n_choices - 1
    n_ocr = {"ocr": k, "answers": 0, "mixed": (k + 1) // 2}[mode]
    picked = ocr_c[:n_ocr]
    picked += [a for a in pool_c if a not in picked][:k - len(picked)]
    picked += [t for t in ocr_c if t not in picked][:k - len(picked)]
    choices = picked + [answer]
    rng.shuffle(choices)
    return choices


def textvqa_qtype(answer: str, ocr: list[str]) -> str:
    """``"in_ocr"`` if every word of the answer is among the OCR tokens, else ``"not_in_ocr"``.

    ``in_ocr`` questions can in principle be answered by reading; the others
    need the OCR to have missed something, or knowledge beyond the text.
    """
    tokens = {_norm(t) for t in ocr}
    return "in_ocr" if answer and all(w in tokens for w in answer.split()) else "not_in_ocr"


@register("textvqa")
def load_textvqa(role: str, n: int, seed: int, opts: argparse.Namespace) -> list[VQASample]:
    """TextVQA as a multiple-choice task.

    * **test** uses the validation split (the test split has no answers),
      starting at ``--test-offset``. It is the same for every seed, so seeds
      measure the variability of the agent, not of the questions.
    * **train** uses the train split; seed ``s`` uses rows ``s*n .. (s+1)*n-1``,
      so different seeds train on different questions (``n`` here is the
      fetched block size, see below).

    The ground truth is the majority human answer (normalised: lower case,
    single spaces). The choices are built by :func:`textvqa_choices`;
    ``meta["answers"]`` keeps all 10 human answers for the soft VQA accuracy.
    Questions answered "unanswerable" by the majority (about 4% of TextVQA)
    are dropped unless ``--keep-unanswerable``. To still return ``n`` samples,
    a block of ``n + n/10 + 5`` rows is fetched per request.
    """
    block = n + n // 10 + 5
    split, start = ("validation", opts.test_offset) if role == "test" else ("train", seed * block)
    rows = _fetch_textvqa(split, start, block, opts.textvqa_cache)
    majorities = [_majority(r["answers"]) for r, _ in rows]
    pool = [a for a in majorities if a != "unanswerable"]
    samples = []
    for (row, img_path), answer in zip(rows, majorities):
        if len(samples) == n:
            break
        if answer == "unanswerable" and not opts.keep_unanswerable:
            continue
        rng = random.Random(f"{row['question_id']}:{seed}")
        choices = textvqa_choices(answer, row["answers"], row["ocr_tokens"], pool, opts.n_choices,
                                  opts.distractors, rng)
        samples.append(VQASample(
            Image.open(img_path).convert("RGB"), row["question"], choices, answer,
            meta={"qtype": textvqa_qtype(answer, row["ocr_tokens"]), "answers": row["answers"],
                  "question_id": row["question_id"], "image_id": row["image_id"],
                  "ocr_tokens": row["ocr_tokens"]}))
    return samples
