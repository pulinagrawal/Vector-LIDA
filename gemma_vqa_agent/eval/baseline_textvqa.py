"""Zero-shot whole-image baseline on TextVQA, paired with an agent evaluation.

No LIDA agent, no eye movements, no learning. For each question, embed the
whole image once and answer with the choice whose hypothesis text
(:data:`~gemma_vqa_agent.core.perception.DEFAULT_HYPOTHESIS_TEMPLATE`, ``kind="query"``,
exactly the agent's) is most similar to it. Then compare, question by
question, with an agent run's ``episodes.csv`` from :mod:`gemma_vqa_agent.eval.evaluate`.

Views scored:

* ``periphery``: the image squashed to ``periphery_px`` (96), pixel-identical to
  the agent's PeripheryNode input;
* ``fovea_res``: the whole image at ``fovea_px`` (384), as one fovea fixation on
  the entire image would see it;
* ``native``: the image as stored (TextVQA images are typically ~1024 px);
* ``text_only``: no image at all; the choice whose hypothesis is most similar to
  the question embedding. With ``--distractors mixed``/``answers``, distractors
  drawn from other questions' answers are often of the wrong kind, so this
  measures how much of the task is solvable without looking.

The test questions *and their choices* must be the agent's: choices are
shuffled with ``question_id:seed``, so ``--seed``, ``--distractors``,
``--n-choices``, ``--test-offset`` and ``--keep-unanswerable`` must match the
agent run. By default they are read from the agent run's ``summary.json``, and
every question, ground truth and agent answer is checked against the loaded
samples before anything is scored.

Usage, from the repository root::

    python -m gemma_vqa_agent.eval.baseline_textvqa                                   # vs results/eval_textvqa_mixed
    python -m gemma_vqa_agent.eval.baseline_textvqa --agent-results results/eval_textvqa_ocr --checkpoint 0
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

from gemma_vqa_agent.data.sources import add_dataset_args, load_samples  # noqa: E402
from gemma_vqa_agent.core.environment import FULL_VIEW, crop_box  # noqa: E402
from gemma_vqa_agent.eval.metrics import make_agent_embedder, sample_qtype, vqa_score  # noqa: E402
from gemma_vqa_agent.core.perception import DEFAULT_HYPOTHESIS_TEMPLATE  # noqa: E402

IMAGE_VIEWS = ("periphery", "fovea_res", "native")
VIEWS = IMAGE_VIEWS + ("text_only",)
#: Options that decide which questions and choices are tested; taken from the agent run unless given.
MATCHED = ("seed", "test", "n_choices", "distractors", "keep_unanswerable", "test_offset")


def load_agent(results: Path, checkpoint: int) -> tuple[dict, dict[int, dict]]:
    """The agent run's config and its episodes at ``checkpoint``, keyed by test index."""
    config = json.loads((results / "summary.json").read_text())["config"]
    with open(results / "episodes.csv") as f:
        rows = [r for r in csv.DictReader(f) if int(r["checkpoint"]) == checkpoint]
    if not rows:
        raise SystemExit(f"{results}/episodes.csv has no rows at checkpoint {checkpoint}")
    seeds = {r["seed"] for r in rows}
    if len(seeds) > 1:
        raise SystemExit(f"{results} has several seeds {sorted(seeds)}; pairing needs one")
    return config, {int(r["index"]): r for r in rows}


def check_pairing(samples, agent: dict[int, dict]):
    """Stop unless the agent saw exactly these questions, ground truths and choices."""
    problems = []
    for i, s in enumerate(samples):
        a = agent.get(i)
        if a is None:
            problems.append(f"#{i}: not in the agent run")
        elif a["question"] != s.question or a["ground_truth"] != s.answer:
            problems.append(f"#{i}: agent had {a['question']!r}/{a['ground_truth']!r}, "
                            f"loaded {s.question!r}/{s.answer!r}")
        elif a["answer"] not in s.choices:
            problems.append(f"#{i}: agent answer {a['answer']!r} is not among the loaded choices {s.choices}")
    if problems:
        raise SystemExit("test samples do not match the agent run (check --seed / --distractors / "
                         "--n-choices / --test-offset):\n  " + "\n  ".join(problems[:10]))


def run(embedder, samples, periphery_px: int, fovea_px: int) -> list[dict]:
    """One row per (question, view): the zero-shot answer, its scores and similarity margin."""
    rows = []
    for i, s in enumerate(samples):
        hyps = embedder.embed_texts([DEFAULT_HYPOTHESIS_TEMPLATE.format(question=s.question, choice=c)
                                     for c in s.choices], kind="query")
        rgb = s.image.convert("RGB")
        images = [crop_box(rgb, FULL_VIEW, periphery_px), crop_box(rgb, FULL_VIEW, fovea_px), rgb]
        cues = list(embedder.embed_images(images)) + [embedder.embed_text(s.question, kind="query")]
        for view, cue in zip(VIEWS, cues):
            sims = hyps @ cue
            order = np.argsort(-sims)
            answer = s.choices[order[0]]
            rows.append({
                "index": i, "view": view, "qtype": sample_qtype(s), "question": s.question,
                "answer": answer, "ground_truth": s.answer, "correct": answer == s.answer,
                "vqa_score": vqa_score(answer, s), "n_choices": len(s.choices),
                "margin": round(float(sims[order[0]] - sims[order[1]]), 5),
                "sims": json.dumps({c: round(float(x), 5) for c, x in zip(s.choices, sims)}),
            })
    return rows


def ci(xs: list[float]) -> tuple[float, float, float]:
    """Mean and 95% normal-approximation CI, clipped to [0, 1]."""
    m = statistics.mean(xs)
    h = 1.96 * (statistics.stdev(xs) if len(xs) > 1 else 0.0) / math.sqrt(len(xs))
    return m, max(0.0, m - h), min(1.0, m + h)


def mcnemar(agent_ok: list[bool], base_ok: list[bool]) -> dict:
    """Paired comparison of two classifiers on the same items (continuity-corrected McNemar)."""
    b = sum(a and not z for a, z in zip(agent_ok, base_ok))   # agent right, baseline wrong
    c = sum(z and not a for a, z in zip(agent_ok, base_ok))   # baseline right, agent wrong
    chi = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return {"both": sum(a and z for a, z in zip(agent_ok, base_ok)), "agent_only": b, "baseline_only": c,
            "neither": len(agent_ok) - b - c - sum(a and z for a, z in zip(agent_ok, base_ok)),
            "p": math.erfc(math.sqrt(chi / 2))}


def summarize(rows: list[dict], agent: dict[int, dict]) -> dict:
    agent_rows = [agent[i] for i in sorted({r["index"] for r in rows})]
    qtypes = sorted({r["qtype"] for r in rows})

    def block(correct, scores, qt_of):
        out = {"n": len(correct), "accuracy": ci([float(x) for x in correct])}
        if all(s is not None for s in scores):
            out["vqa_accuracy"] = ci(scores)
        for qt in qtypes:
            sel = [x for x, q in zip(correct, qt_of) if q == qt]
            if sel:
                out[f"accuracy_{qt}"] = statistics.mean(sel)
        return out

    agent_ok = [a["correct"] == "True" for a in agent_rows]
    agent_vqa = [float(a["vqa_score"]) if a.get("vqa_score") not in (None, "") else None for a in agent_rows]
    out = {"agent": block(agent_ok, agent_vqa, [a["qtype"] for a in agent_rows]),
           "chance": statistics.mean(1 / int(a.get("n_choices") or 4) for a in agent_rows), "views": {}}
    out["agent"]["timeout_rate"] = statistics.mean(a["timed_out"] == "True" for a in agent_rows)
    for view in VIEWS:
        vr = sorted((r for r in rows if r["view"] == view), key=lambda r: r["index"])
        base_ok = [r["correct"] for r in vr]
        m = block(base_ok, [r["vqa_score"] for r in vr], [r["qtype"] for r in vr])
        m["vs_agent"] = mcnemar(agent_ok, base_ok)
        if all(x is not None for x in agent_vqa) and all(r["vqa_score"] is not None for r in vr):
            m["vs_agent"]["vqa_diff"] = ci([a - r["vqa_score"] for a, r in zip(agent_vqa, vr)])
        m["mean_margin"] = statistics.mean(r["margin"] for r in vr)
        out["views"][view] = m
    return out


def pct(t) -> str:
    return f"{100 * t[0]:5.1f}% [{100 * t[1]:4.1f}–{100 * t[2]:5.1f}]"


def print_summary(s: dict, qtypes: list[str], title: str):
    print(f"\n{title}")
    head = f"  {'':<20} {'accuracy':>21}  {'VQA accuracy':>21}  " + "  ".join(f"{q:>10}" for q in qtypes)
    print(head + "  vs agent: both✓ agent-only✓ base-only✓ neither  McNemar p")
    a = s["agent"]
    print(f"  {'agent':<20} {pct(a['accuracy'])}  {pct(a['vqa_accuracy']) if 'vqa_accuracy' in a else '—':>21}  "
          + "  ".join(f"{100 * a.get(f'accuracy_{q}', float('nan')):>9.1f}%" for q in qtypes)
          + f"  (timeouts {100 * a['timeout_rate']:.0f}%)")
    for view, m in s["views"].items():
        v = m["vs_agent"]
        print(f"  {'zero-shot ' + view:<20} {pct(m['accuracy'])}  "
              f"{pct(m['vqa_accuracy']) if 'vqa_accuracy' in m else '—':>21}  "
              + "  ".join(f"{100 * m.get(f'accuracy_{q}', float('nan')):>9.1f}%" for q in qtypes)
              + f"  {v['both']:>13} {v['agent_only']:>11} {v['baseline_only']:>10} {v['neither']:>7}  {v['p']:.1e}")
    print(f"  {'chance':<20} {100 * s['chance']:5.1f}%")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zero-shot whole-image TextVQA baseline, paired with an agent run",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_dataset_args(ap)
    ap.set_defaults(dataset="textvqa")
    ap.add_argument("--agent-results", type=Path, default=Path("results") / "eval_textvqa_mixed",
                    help="an evaluate.py output directory (summary.json + episodes.csv)")
    ap.add_argument("--checkpoint", type=int, default=0, help="which of the agent's checkpoints to compare with")
    ap.add_argument("--seed", type=int, default=None, help="default: the agent run's (single) seed")
    ap.add_argument("--test", type=int, default=None, help="default: the agent run's --test")
    ap.add_argument("--embedder", default="ollama", choices=["ollama", "toy"])
    ap.add_argument("--ollama-model", default="embeddinggemma-2:740m")
    ap.add_argument("--toy-acuity", type=float, default=0.02)
    ap.add_argument("--no-cache", dest="cache", action="store_false")
    ap.add_argument("--periphery-px", type=int, default=96)
    ap.add_argument("--fovea-px", type=int, default=384)
    ap.add_argument("--out", type=Path, default=None, help="default: results/baseline_textvqa_<timestamp>")
    args = ap.parse_args(argv)

    config, agent = load_agent(args.agent_results, args.checkpoint)
    if config.get("dataset") != args.dataset:
        raise SystemExit(f"agent run used dataset {config.get('dataset')!r}, not {args.dataset!r}")
    # the agent run's choice-defining options, unless overridden on the command line
    defaults = ap.parse_args([])
    for k in MATCHED:
        given = getattr(args, k)
        agent_v = config["seeds"][0] if k == "seed" else config.get(k)
        if given is None or (given == getattr(defaults, k) and agent_v is not None):
            setattr(args, k, agent_v)
        elif given != agent_v:
            print(f"  note: --{k.replace('_', '-')} {given} differs from the agent run's {agent_v}")
    if args.out is None:
        args.out = Path("results") / time.strftime("baseline_textvqa_%Y%m%d_%H%M%S")

    samples = load_samples(args.dataset, "test", args.test, args.seed, args)
    check_pairing(samples, agent)
    print(f"Paired with {args.agent_results} (checkpoint {args.checkpoint}): {len(samples)} questions, "
          f"seed {args.seed}, distractors={args.distractors}, {args.n_choices} choices")

    embedder = make_agent_embedder(args)
    t0 = time.time()
    rows = run(embedder, samples, args.periphery_px, args.fovea_px)
    summary = summarize(rows, agent)
    qtypes = sorted({r["qtype"] for r in rows})
    print_summary(summary, qtypes, f"TextVQA ({args.distractors} distractors): agent vs zero-shot, same questions")
    if hasattr(embedder, "hits"):
        print(f"\nembedding cache: {embedder.hits} hits, {embedder.misses} misses ({embedder.path})")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(
        {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
         "hypothesis_template": DEFAULT_HYPOTHESIS_TEMPLATE, "wall_seconds": time.time() - t0, **summary}, indent=2))
    with open(args.out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["agent_answer", "agent_correct"])
        w.writeheader()
        w.writerows({**r, "agent_answer": agent[r["index"]]["answer"], "agent_correct": agent[r["index"]]["correct"]}
                    for r in rows)
    print(f"Wrote {args.out}/summary.json, episodes.csv")
    return summary


if __name__ == "__main__":
    main()
