"""Zero-shot whole-image baseline for the synthetic VQA scenes.

No LIDA agent, no eye movements, no learning: for each question, embed the
whole image once and answer with the choice whose hypothesis text is most
similar to it. The hypothesis texts are exactly the agent's
(:data:`~gemma_vqa_agent.core.perception.DEFAULT_HYPOTHESIS_TEMPLATE`, ``kind="query"``),
so the only difference from the agent is *how the image is looked at*.

Three whole-image views are scored:

* ``periphery``: the image at ``periphery_px`` (96), pixel-identical to the
  agent's PeripheryNode input (and so sharing its embedding-cache entries);
* ``fovea_res``: the whole image at ``fovea_px`` (384), i.e. what one fovea
  fixation on the entire scene would see;
* ``native``: the image at its native resolution (512).

The test scenes are the ones :mod:`gemma_vqa_agent.eval.evaluate` uses
(``synthetic_samples(test, seed=seed + 10_000)``). Scene generation is
sequential, so the first 30 scenes of a seed are also those of
``agent.py --test 30`` with the same seed.

Usage, from the repository root::

    python -m gemma_vqa_agent.eval.baseline_synthetic                       # ollama, seeds 0 1 2, 100 scenes each
    python -m gemma_vqa_agent.eval.baseline_synthetic --embedder toy --seeds 0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gemma_vqa_agent.core.environment import FULL_VIEW, crop_box  # noqa: E402
from gemma_vqa_agent.data.sources import TEST_SEED_OFFSET  # noqa: E402
from gemma_vqa_agent.data.synthetic import synthetic_samples  # noqa: E402
from gemma_vqa_agent.eval.metrics import make_agent_embedder, question_type  # noqa: E402
from gemma_vqa_agent.core.perception import DEFAULT_HYPOTHESIS_TEMPLATE  # noqa: E402

VIEWS = ("periphery", "fovea_res", "native")


def views(image, periphery_px: int, fovea_px: int) -> dict:
    """The three whole-image views, built exactly as the environment builds its stimuli."""
    rgb = image.convert("RGB")
    return {"periphery": crop_box(rgb, FULL_VIEW, periphery_px),
            "fovea_res": crop_box(rgb, FULL_VIEW, fovea_px),
            "native": rgb}


def run(embedder, samples, seed: int, periphery_px: int, fovea_px: int) -> list[dict]:
    """One row per (scene, view): the zero-shot answer and its similarity margin."""
    rows = []
    for i, s in enumerate(samples):
        hyps = embedder.embed_texts([DEFAULT_HYPOTHESIS_TEMPLATE.format(question=s.question, choice=c)
                                     for c in s.choices], kind="query")
        vs = views(s.image, periphery_px, fovea_px)
        embs = embedder.embed_images([vs[v] for v in VIEWS])
        for view, e in zip(VIEWS, embs):
            sims = hyps @ e
            order = np.argsort(-sims)
            answer = s.choices[order[0]]
            rows.append({
                "seed": seed, "index": i, "view": view, "qtype": question_type(s.question),
                "question": s.question, "answer": answer, "ground_truth": s.answer,
                "correct": answer == s.answer, "n_choices": len(s.choices),
                "margin": round(float(sims[order[0]] - sims[order[1]]), 5),
                "sims": json.dumps({c: round(float(x), 5) for c, x in zip(s.choices, sims)}),
            })
    return rows


def summarize(rows: list[dict], first_n: int | None = None) -> dict:
    """Accuracy (with a 95% normal CI over pooled scenes) per view, overall and per question type."""
    out = {}
    for view in VIEWS:
        vr = [r for r in rows if r["view"] == view and (first_n is None or r["index"] < first_n)]
        if not vr:
            continue
        acc = statistics.mean(r["correct"] for r in vr)
        half = 1.96 * math.sqrt(max(acc * (1 - acc), 1e-12) / len(vr))
        per_seed = [statistics.mean(r["correct"] for r in vr if r["seed"] == sd) for sd in sorted({r["seed"] for r in vr})]
        out[view] = {
            "n": len(vr), "accuracy": acc, "ci95": [max(0.0, acc - half), min(1.0, acc + half)],
            "accuracy_per_seed": per_seed,
            "chance": statistics.mean(1 / r["n_choices"] for r in vr),
            **{f"accuracy_{qt}": statistics.mean(r["correct"] for r in vr if r["qtype"] == qt)
               for qt in sorted({r["qtype"] for r in vr})},
            "mean_margin": statistics.mean(r["margin"] for r in vr),
        }
    return out


def print_summary(title: str, summary: dict):
    print(f"\n{title}")
    print(f"  {'view':<10} {'n':>4}  {'accuracy':>8}  {'95% CI':>13}  {'color':>6}  {'shape':>6}  {'chance':>6}  per seed")
    for view, m in summary.items():
        print(f"  {view:<10} {m['n']:>4}  {100 * m['accuracy']:>7.1f}%  "
              f"{f'{100 * m['ci95'][0]:.1f}–{100 * m['ci95'][1]:.1f}%':>13}  "
              f"{100 * m.get('accuracy_color', float('nan')):>5.1f}%  {100 * m.get('accuracy_shape', float('nan')):>5.1f}%  "
              f"{100 * m['chance']:>5.1f}%  " + " ".join(f"{100 * a:.0f}%" for a in m["accuracy_per_seed"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zero-shot whole-image baseline (no agent)",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--test", type=int, default=100, help="held-out scenes per seed")
    ap.add_argument("--embedder", default="ollama", choices=["ollama", "toy"])
    ap.add_argument("--ollama-model", default="embeddinggemma-2:740m")
    ap.add_argument("--toy-acuity", type=float, default=0.02)
    ap.add_argument("--no-cache", dest="cache", action="store_false")
    ap.add_argument("--periphery-px", type=int, default=96)
    ap.add_argument("--fovea-px", type=int, default=384)
    ap.add_argument("--out", type=Path, default=Path("results") / time.strftime("baseline_%Y%m%d_%H%M%S"))
    args = ap.parse_args(argv)

    embedder = make_agent_embedder(args)
    t0 = time.time()
    rows = []
    for seed in args.seeds:
        samples = synthetic_samples(args.test, seed=seed + TEST_SEED_OFFSET)
        rows += run(embedder, samples, seed, args.periphery_px, args.fovea_px)
        print(f"  seed={seed} done ({time.time() - t0:.0f}s)", flush=True)

    summary = summarize(rows)
    print_summary(f"Zero-shot whole-image baseline, seeds {args.seeds}, {args.test} scenes each", summary)
    first30 = summarize(rows, first_n=30) if args.test > 30 else None
    if first30:
        print_summary("Same, first 30 scenes per seed (the scenes of `agent.py --test 30`)", first30)
    if hasattr(embedder, "hits"):
        print(f"\nembedding cache: {embedder.hits} hits, {embedder.misses} misses ({embedder.path})")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(
        {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
         "hypothesis_template": DEFAULT_HYPOTHESIS_TEMPLATE, "wall_seconds": time.time() - t0,
         "views": summary, "first30": first30}, indent=2))
    with open(args.out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.out}/summary.json, episodes.csv")
    return summary


if __name__ == "__main__":
    main()
