"""Performance evaluation of :class:`~gemma_vqa_agent.agent.VQALidaAgent`.

For each seed, a fresh agent is trained in chunks and, after each chunk
(the *checkpoints*), it is evaluated with procedural memory frozen on the same
held-out test set. This gives a learning curve; the last checkpoint is the final
performance. The agent only ever runs through :meth:`VQALidaAgent.run`, so the
full cognitive cycle (PM → ACS → Behavior → SMS) is what is being measured.
The evaluator observes by wrapping :meth:`VQALidaAgent.step`; it never changes
what the agent does.

Metrics per checkpoint (mean ± std across seeds, plus a 95% CI on accuracy):

* ``accuracy`` overall and per question type (``color`` / ``shape``), against
  ``chance`` (mean 1 / number of choices);
* ``timeout_rate``: episodes where no answer became conscious and the agent fell
  back to the strongest AnswerNode at ``max_cycles_per_episode``;
* ``accuracy_reported`` / ``accuracy_timeout``: accuracy split by how the answer
  was produced;
* ``mean_cycles`` and ``mean_saccades`` per episode;
* ``target_hit_rate``: episodes in which some fixation's bounds contained the
  centre of the object the question is about (``meta["target"]``), and
  ``start_hit_rate``, the same for the starting fixation alone (a hit by luck);
  ``accuracy_target_seen`` / ``accuracy_target_missed`` split accuracy by it.
  This shows whether the eye finds the object, independently of the answer;
* ``action_mix``: fraction of cycles selecting each action (``None`` = no behavior);
* ``schemes``: procedural-memory size; ``ms_per_cycle``: wall time.

Outputs (in ``--out``): ``summary.json`` (config + aggregated metrics),
``episodes.csv`` (one row per test episode), ``checkpoints.csv`` (one row per
seed × checkpoint) and, if matplotlib is installed, ``learning_curve.png``.

Datasets (``--dataset``, see :mod:`gemma_vqa_agent.data_sources` to add one):
``synthetic`` (default), ``textvqa`` (multiple-choice TextVQA, downloaded on
first use) and ``json`` (your own images). Datasets may set ``meta["qtype"]``
(per-type accuracy columns) and ``meta["answers"]`` (adds ``vqa_accuracy``, the
soft VQA score ``min(#humans who gave the answer / 3, 1)``). Metrics a dataset
can't provide (e.g. target hits without ``meta["target"]``) are left out.

Usage, from the repository root::

    python -m gemma_vqa_agent.evaluate                                    # synthetic, toy embedder
    python -m gemma_vqa_agent.evaluate --seeds 0 1 2 3 4 --train 100 --checkpoints 0 25 50 100
    python -m gemma_vqa_agent.evaluate --embedder ollama --seeds 0 1 2
    python -m gemma_vqa_agent.evaluate --dataset textvqa --embedder ollama --train 50 --test 100
    python -m gemma_vqa_agent.evaluate --dataset textvqa --embedder ollama --distractors ocr --n-choices 4
    python -m gemma_vqa_agent.evaluate --dataset json --data my_vqa.json --test 20
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemma_vqa_agent.agent import VQAConfig, VQALidaAgent
from gemma_vqa_agent.data_sources import (TEST_SEED_OFFSET, _synthetic_qtype, add_dataset_args,  # noqa: F401
                                          load_samples)
from gemma_vqa_agent.embedders import make_embedder
from gemma_vqa_agent.environment import VQAEnvironment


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


class StepRecorder:
    """Wraps ``agent.step`` to record, per episode, cycles, wall time and whether it timed out."""

    def __init__(self, agent: VQALidaAgent):
        self.agent = agent
        self.episodes: dict[int, dict] = {}
        self._step = agent.step
        agent.step = self  # instance attribute shadows the method; agent.run calls self.step

    def __call__(self, stimuli):
        t0 = time.perf_counter()
        commands = self._step(stimuli)
        dt = time.perf_counter() - t0
        if not stimuli.get("done"):
            ep = self.episodes.setdefault(stimuli["episode"], {"cycles": 0, "seconds": 0.0, "timed_out": False})
            ep["cycles"] += 1
            ep["seconds"] += dt
            if commands and commands.get("answer") is not None:
                ep["timed_out"] = self.agent._timed_out
        return commands

    def reset(self):
        self.episodes.clear()


def make_agent_embedder(args):
    if args.embedder == "ollama":
        return make_embedder("ollama", model=args.ollama_model, cache=args.cache)
    return make_embedder("toy", min_blob_fraction=args.toy_acuity)


def evaluate(agent: VQALidaAgent, recorder: StepRecorder, test_samples, seed: int, checkpoint: int):
    """Run one frozen evaluation; returns (checkpoint row, episode rows)."""
    agent.trace.clear()
    recorder.reset()
    env = VQAEnvironment(test_samples)
    results = agent.run(env, learn=False)

    actions = Counter(str(t["action"]) for t in agent.trace)
    bounds = {}
    for t in agent.trace:
        bounds.setdefault(t["episode"], []).append(tuple(t["bounds"]))
    n_cycles = sum(actions.values())
    episodes = []
    for r in results:
        rec = recorder.episodes.get(r["index"], {"cycles": 0, "seconds": 0.0, "timed_out": False})
        sample = test_samples[r["index"]]
        episodes.append({
            "seed": seed, "checkpoint": checkpoint, "index": r["index"],
            "qtype": sample_qtype(sample), "question": r["question"],
            "answer": r["answer"], "ground_truth": r["ground_truth"], "correct": r["correct"],
            "vqa_score": vqa_score(r["answer"], sample),
            "n_choices": len(sample.choices), "saccades": r["fixations"],
            "cycles": rec["cycles"], "timed_out": rec["timed_out"], "seconds": round(rec["seconds"], 4),
            **target_fixations(bounds.get(r["index"], []), sample),
        })

    def acc(rows):
        scored = [e["correct"] for e in rows if e["correct"] is not None]
        return sum(scored) / len(scored) if scored else None

    def rate(key):
        vals = [e[key] for e in episodes if e[key] is not None]
        return statistics.mean(vals) if vals else None

    row = {
        "seed": seed, "checkpoint": checkpoint, "episodes": len(episodes),
        "accuracy": acc(episodes),
        "vqa_accuracy": rate("vqa_score"),
        "chance":statistics.mean(1 / e["n_choices"] for e in episodes),
        "timeout_rate": statistics.mean(e["timed_out"] for e in episodes),
        "accuracy_reported": acc([e for e in episodes if not e["timed_out"]]),
        "accuracy_timeout": acc([e for e in episodes if e["timed_out"]]),
        "mean_cycles": statistics.mean(e["cycles"] for e in episodes),
        "mean_saccades": statistics.mean(e["saccades"] for e in episodes),
        "target_hit_rate": rate("target_seen"),
        "start_hit_rate": rate("target_in_start"),
        "accuracy_target_seen": acc([e for e in episodes if e["target_seen"]]),
        "accuracy_target_missed": acc([e for e in episodes if e["target_seen"] is False]),
        "schemes": len(agent.procedural_system.pm.schemes),
        "ms_per_cycle": 1000 * sum(e["seconds"] for e in episodes) / max(n_cycles, 1),
        "action_mix": {a: c / n_cycles for a, c in sorted(actions.items())} if n_cycles else {},
    }
    for qt in sorted({e["qtype"] for e in episodes}):
        row[f"accuracy_{qt}"] = acc([e for e in episodes if e["qtype"] == qt])
    return row, episodes


def run_seed(args, embedder, seed: int):
    """Train one fresh agent in chunks, evaluating at every checkpoint."""
    agent = VQALidaAgent(embedder, VQAConfig(seed=seed, deterministic=args.deterministic,
                                             max_cycles_per_episode=args.max_cycles))
    recorder = StepRecorder(agent)
    train_samples = load_samples(args.dataset, "train", args.train, seed, args)
    test_samples = load_samples(args.dataset, "test", args.test, seed, args)
    if not test_samples:
        raise SystemExit(f"dataset {args.dataset!r} returned no test samples")
    if len(train_samples) < args.train:
        print(f"  note: only {len(train_samples)} training samples available (asked for {args.train})")

    rows, episodes, trained, train_correct = [], [], 0, []
    for cp in args.checkpoints:
        if cp > trained:
            env = VQAEnvironment(train_samples[trained:cp])
            agent.run(env, learn=True)
            train_correct += [r["correct"] for r in env.results if r["correct"] is not None]
            trained = cp
        row, eps = evaluate(agent, recorder, test_samples, seed, cp)
        row["train_accuracy_so_far"] = sum(train_correct) / len(train_correct) if train_correct else None
        rows.append(row)
        episodes += eps
        print(f"  seed={seed} trained={cp:>4} acc={row['accuracy']:.3f} timeout={row['timeout_rate']:.2f} "
              f"cycles={row['mean_cycles']:.1f} saccades={row['mean_saccades']:.1f} schemes={row['schemes']}",
              flush=True)
    return rows, episodes


def aggregate(rows: list[dict]) -> list[dict]:
    """Mean/std (and a 95% CI on accuracy) of every numeric metric, per checkpoint."""
    out = []
    for cp in sorted({r["checkpoint"] for r in rows}):
        group = [r for r in rows if r["checkpoint"] == cp]
        agg = {"checkpoint": cp, "seeds": len(group)}
        keys = [k for k in group[0] if k not in ("seed", "checkpoint", "action_mix")]
        for k in keys:
            vals = [r[k] for r in group if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
            if not vals:
                agg[k] = None
                continue
            m = statistics.mean(vals)
            s = statistics.stdev(vals) if len(vals) > 1 else 0.0
            agg[k] = {"mean": m, "std": s}
            if k == "accuracy":
                n = len(vals) * group[0]["episodes"]  # pooled episodes
                half = 1.96 * math.sqrt(max(m * (1 - m), 1e-12) / n)
                agg[k]["ci95"] = [max(0.0, m - half), min(1.0, m + half)]
        mix = Counter()
        for r in group:
            mix.update(r["action_mix"])
        agg["action_mix"] = {a: v / len(group) for a, v in sorted(mix.items(), key=lambda kv: -kv[1])}
        out.append(agg)
    return out


def fmt(stat, pct=False, digits=2):
    if stat is None:
        return "—"
    m, s = stat["mean"], stat["std"]
    return f"{100 * m:.1f}±{100 * s:.1f}%" if pct else f"{m:.{digits}f}±{s:.{digits}f}"


def qtypes(agg: list[dict]) -> list[str]:
    """Question types that have an accuracy column, e.g. ``["color", "shape"]``."""
    skip = {"reported", "timeout", "target_seen", "target_missed"}
    return sorted({k[len("accuracy_"):] for a in agg for k in a
                   if k.startswith("accuracy_") and k[len("accuracy_"):] not in skip})


def print_report(agg: list[dict]):
    # (header, metric key, as percentage); columns that are empty for this dataset are dropped
    cols = [("accuracy", "accuracy", True), ("vqa acc", "vqa_accuracy", True), ("chance", "chance", True),
            *[(qt, f"accuracy_{qt}", True) for qt in qtypes(agg)],
            ("timeout", "timeout_rate", True), ("acc|reported", "accuracy_reported", True),
            ("acc|timeout", "accuracy_timeout", True), ("hit", "target_hit_rate", True),
            ("start hit", "start_hit_rate", True), ("acc|hit", "accuracy_target_seen", True),
            ("acc|miss", "accuracy_target_missed", True), ("cycles", "mean_cycles", False),
            ("saccades", "mean_saccades", False), ("schemes", "schemes", False), ("ms/cycle", "ms_per_cycle", False)]
    cols = [("trained", None, False)] + [c for c in cols if any(a.get(c[1]) for a in agg)]
    table = [[c for c, _, _ in cols]]
    for a in agg:
        table.append([str(a["checkpoint"])] + [fmt(a.get(k), pct) for _, k, pct in cols[1:]])
    widths = [max(len(r[i]) for r in table) for i in range(len(cols))]
    print()
    for i, r in enumerate(table):
        print("  ".join(v.rjust(w) for v, w in zip(r, widths)))
        if i == 0:
            print("  ".join("-" * w for w in widths))
    final = agg[-1]
    ci = final["accuracy"].get("ci95") if final["accuracy"] else None
    if ci:
        print(f"\nFinal accuracy after {final['checkpoint']} training episodes: "
              f"{100 * final['accuracy']['mean']:.1f}% (95% CI {100 * ci[0]:.1f}–{100 * ci[1]:.1f}%, "
              f"{final['seeds']} seed(s)); chance {100 * final['chance']['mean']:.1f}%"
              + (f"; VQA accuracy {100 * final['vqa_accuracy']['mean']:.1f}%" if final.get("vqa_accuracy") else ""))
    print("Action mix (final): " + ", ".join(f"{a}={100 * v:.0f}%" for a, v in final["action_mix"].items()))


def plot(agg: list[dict], path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    x = [a["checkpoint"] for a in agg]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for key, label in [("accuracy", "overall"), *[(f"accuracy_{qt}", f"{qt} Qs") for qt in qtypes(agg)]]:
        pts = [(xi, a[key]) for xi, a in zip(x, agg) if a.get(key)]
        if pts:
            xs, st = zip(*pts)
            m = [s["mean"] for s in st]
            sd = [s["std"] for s in st]
            ax1.plot(xs, m, marker="o", label=label)
            if key == "accuracy":
                ax1.fill_between(xs, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], alpha=0.2)
    ax1.plot(x, [a["chance"]["mean"] for a in agg], ls="--", color="grey", label="chance")
    ax1.set(xlabel="training episodes", ylabel="held-out accuracy", ylim=(0, 1), title="Accuracy")
    ax1.legend()
    ax2.plot(x, [a["mean_cycles"]["mean"] for a in agg], marker="o", label="cycles / episode")
    ax2.plot(x, [a["mean_saccades"]["mean"] for a in agg], marker="o", label="saccades / episode")
    ax2b = ax2.twinx()
    ax2b.plot(x, [a["timeout_rate"]["mean"] for a in agg], marker="s", color="tab:red", label="timeout rate")
    ax2b.set(ylim=(0, 1), ylabel="timeout rate")
    ax2.set(xlabel="training episodes", title="Effort")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate the LIDA VQA agent's performance",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_dataset_args(ap)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--train", type=int, default=50, help="total training episodes per seed")
    ap.add_argument("--test", type=int, default=50, help="held-out test episodes per seed")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=None,
                    help="training-episode counts to evaluate at (default: 0, train/4, train/2, 3train/4, train)")
    ap.add_argument("--max-cycles", type=int, default=VQAConfig.max_cycles_per_episode)
    ap.add_argument("--embedder", default="toy", choices=["ollama", "toy"])
    ap.add_argument("--ollama-model", default="embeddinggemma-2:740m")
    ap.add_argument("--toy-acuity", type=float, default=0.02)
    ap.add_argument("--no-cache", dest="cache", action="store_false",
                    help="don't use the on-disk embedding cache (on by default for ollama)")
    ap.add_argument("--no-deterministic", dest="deterministic", action="store_false",
                    help="use the stock (address-ordered) CSM; runs are then not exactly reproducible")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: results/eval_<dataset>_<timestamp>)")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = Path("results") / time.strftime(f"eval_{args.dataset}_%Y%m%d_%H%M%S")

    if args.checkpoints is None:
        args.checkpoints = sorted({0, args.train // 4, args.train // 2, 3 * args.train // 4, args.train})
    args.checkpoints = sorted({c for c in args.checkpoints if 0 <= c <= args.train})

    import logging
    logging.disable(logging.INFO)  # the environment logs every answer at INFO

    embedder = make_agent_embedder(args)
    print(f"Evaluating on {args.dataset} ({args.embedder} embedder) seeds={args.seeds} "
          f"checkpoints={args.checkpoints} "
          f"test={args.test}")
    t0 = time.time()
    rows, episodes = [], []
    for seed in args.seeds:
        r, e = run_seed(args, embedder, seed)
        rows += r
        episodes += e
    agg = aggregate(rows)
    print_report(agg)

    args.out.mkdir(parents=True, exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config["agent_config"] = asdict(VQAConfig(max_cycles_per_episode=args.max_cycles))
    (args.out / "summary.json").write_text(json.dumps(
        {"config": config, "wall_seconds": time.time() - t0, "checkpoints": agg}, indent=2))
    with open(args.out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(episodes[0]))
        w.writeheader()
        w.writerows(episodes)
    with open(args.out / "checkpoints.csv", "w", newline="") as f:
        flat = [{**{k: v for k, v in r.items() if k != "action_mix"},
                 **{f"action:{a}": v for a, v in r["action_mix"].items()}} for r in rows]
        fields = list(dict.fromkeys(k for r in flat for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(flat)
    png = plot(agg, args.out / "learning_curve.png")
    print(f"\nWrote {args.out}/summary.json, episodes.csv, checkpoints.csv" + (", learning_curve.png" if png else ""))
    return agg


if __name__ == "__main__":
    main()
