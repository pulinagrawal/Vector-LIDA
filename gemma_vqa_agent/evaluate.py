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
* ``action_mix``: fraction of cycles selecting each action (``None`` = no behavior);
* ``schemes``: procedural-memory size; ``ms_per_cycle``: wall time.

Outputs (in ``--out``): ``summary.json`` (config + aggregated metrics),
``episodes.csv`` (one row per test episode), ``checkpoints.csv`` (one row per
seed × checkpoint) and, if matplotlib is installed, ``learning_curve.png``.

Usage, from the repository root::

    python -m gemma_vqa_agent.evaluate                                    # ollama, 3 seeds
    python -m gemma_vqa_agent.evaluate --seeds 0 1 2 3 4 --train 100 --checkpoints 0 25 50 100
    python -m gemma_vqa_agent.evaluate --embedder toy --seeds 0 1 2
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
from gemma_vqa_agent.embedders import make_embedder
from gemma_vqa_agent.environment import VQAEnvironment, synthetic_samples

TEST_SEED_OFFSET = 10_000  # same convention as agent.main: test scenes never overlap training scenes


def question_type(question: str) -> str:
    """``"color"``, ``"shape"`` or ``"other"`` for a synthetic question."""
    q = question.lower()
    return "color" if q.startswith("what color") else "shape" if q.startswith("what shape") else "other"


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
        return make_embedder("ollama", model=args.ollama_model)
    return make_embedder("toy", min_blob_fraction=args.toy_acuity)


def evaluate(agent: VQALidaAgent, recorder: StepRecorder, test_samples, seed: int, checkpoint: int):
    """Run one frozen evaluation; returns (checkpoint row, episode rows)."""
    agent.trace.clear()
    recorder.reset()
    env = VQAEnvironment(test_samples)
    results = agent.run(env, learn=False)

    actions = Counter(str(t["action"]) for t in agent.trace)
    n_cycles = sum(actions.values())
    episodes = []
    for r in results:
        rec = recorder.episodes.get(r["index"], {"cycles": 0, "seconds": 0.0, "timed_out": False})
        sample = test_samples[r["index"]]
        episodes.append({
            "seed": seed, "checkpoint": checkpoint, "index": r["index"],
            "qtype": question_type(r["question"]), "question": r["question"],
            "answer": r["answer"], "ground_truth": r["ground_truth"], "correct": r["correct"],
            "n_choices": len(sample.choices), "saccades": r["fixations"],
            "cycles": rec["cycles"], "timed_out": rec["timed_out"], "seconds": round(rec["seconds"], 4),
        })

    def acc(rows):
        scored = [e["correct"] for e in rows if e["correct"] is not None]
        return sum(scored) / len(scored) if scored else None

    row = {
        "seed": seed, "checkpoint": checkpoint, "episodes": len(episodes),
        "accuracy": acc(episodes),
        "chance": statistics.mean(1 / e["n_choices"] for e in episodes),
        "timeout_rate": statistics.mean(e["timed_out"] for e in episodes),
        "accuracy_reported": acc([e for e in episodes if not e["timed_out"]]),
        "accuracy_timeout": acc([e for e in episodes if e["timed_out"]]),
        "mean_cycles": statistics.mean(e["cycles"] for e in episodes),
        "mean_saccades": statistics.mean(e["saccades"] for e in episodes),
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
    train_samples = synthetic_samples(args.train, seed=seed) if args.train else []
    test_samples = synthetic_samples(args.test, seed=seed + TEST_SEED_OFFSET)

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


def print_report(agg: list[dict]):
    cols = [("trained", None), ("accuracy", True), ("chance", True), ("color", True), ("shape", True),
            ("timeout", True), ("acc|reported", True), ("acc|timeout", True), ("cycles", False),
            ("saccades", False), ("schemes", False), ("ms/cycle", False)]
    keys = [None, "accuracy", "chance", "accuracy_color", "accuracy_shape", "timeout_rate",
            "accuracy_reported", "accuracy_timeout", "mean_cycles", "mean_saccades", "schemes", "ms_per_cycle"]
    table = [[c for c, _ in cols]]
    for a in agg:
        table.append([str(a["checkpoint"])] + [fmt(a.get(k), pct) for (_, pct), k in zip(cols[1:], keys[1:])])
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
              f"{final['seeds']} seed(s)); chance {100 * final['chance']['mean']:.1f}%")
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
    for key, label in [("accuracy", "overall"), ("accuracy_color", "color Qs"), ("accuracy_shape", "shape Qs")]:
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
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--train", type=int, default=60, help="total training episodes per seed")
    ap.add_argument("--test", type=int, default=30, help="held-out test episodes per seed")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=None,
                    help="training-episode counts to evaluate at (default: 0, train/4, train/2, 3train/4, train)")
    ap.add_argument("--max-cycles", type=int, default=VQAConfig.max_cycles_per_episode)
    ap.add_argument("--embedder", default="ollama", choices=["ollama", "toy"])
    ap.add_argument("--ollama-model", default="embeddinggemma-2:740m")
    ap.add_argument("--toy-acuity", type=float, default=0.02)
    ap.add_argument("--no-deterministic", dest="deterministic", action="store_false",
                    help="use the stock (address-ordered) CSM; runs are then not exactly reproducible")
    ap.add_argument("--out", type=Path, default=Path("results") / time.strftime("eval_%Y%m%d_%H%M%S"))
    args = ap.parse_args(argv)

    if args.checkpoints is None:
        args.checkpoints = sorted({0, args.train // 4, args.train // 2, 3 * args.train // 4, args.train})
    args.checkpoints = sorted({c for c in args.checkpoints if 0 <= c <= args.train})

    import logging
    logging.disable(logging.INFO)  # the environment logs every answer at INFO

    embedder = make_agent_embedder(args)
    print(f"Evaluating ({args.embedder} embedder) seeds={args.seeds} checkpoints={args.checkpoints} "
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
