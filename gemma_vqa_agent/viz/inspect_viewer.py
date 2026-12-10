"""Inspect chosen questions side by side: the LIDA agent, cycle by cycle, and the zero-shot baseline.

A generic version of :mod:`gemma_vqa_agent.viz.debug_viewer` for any dataset in
:mod:`gemma_vqa_agent.data.sources` and any hand-picked set of questions.

1. **Select** test questions: by index (``--indices``), or from a CSV with an
   ``index`` column, such as ``episodes.csv`` from ``evaluate.py``,
   ``baseline.py`` or ``textvqa_baseline.py``, narrowed with ``--where
   column=value`` (repeatable). Without either, all ``--test`` questions are used.
2. **Run them through**: each question is answered by a fresh, untrained agent
   (``agent.run``, procedural memory frozen) and scored zero-shot on four
   views: the whole image at 96 px (the agent's periphery), at 384 px, as
   stored, and with no image (text only). A summary table is printed, and
   ``--outcome`` keeps only e.g. the questions that only the agent got right.
3. **Execute each question in the window**: opening a question builds another
   fresh agent and runs it one real cognitive cycle per key press, through
   :class:`~gemma_vqa_agent.viz.debug_viewer.DebugSession` (the same probe and panels as
   ``debug_viewer``). Cycles already executed are kept, so you can step back.

Every frame adds a **comparison panel**: for each choice, the cosine similarity
of its hypothesis text to each zero-shot view, to *the agent's current fovea
crop*, to that crop aligned with the question (``normalize(fovea + question)``,
the cue ``support:fixation`` matches against the hypotheses), and the agent's
AnswerNode activation after this cycle. ★ marks each column's pick. This shows *where*
the agent's evidence diverges from the whole-image baseline.

Each question runs in a fresh agent, so its result does not depend on which
other questions were selected. With ``--agent-results`` (an ``evaluate.py``
output directory) each question also shows whether the answer here matches the
answer recorded in that evaluation run.

Usage, from the repository root::

    # TextVQA not_in_ocr questions that only the agent got right (paired baseline CSV)
    python -m gemma_vqa_agent.viz.inspect_viewer --dataset textvqa \\
        --questions results/baseline_textvqa_20261204_140105/episodes.csv \\
        --where view=fovea_res --where qtype=not_in_ocr --where agent_correct=True --where correct=False \\
        --agent-results results/eval_textvqa_mixed

    # specific questions, keep only those the 384 px baseline wins
    python -m gemma_vqa_agent.viz.inspect_viewer --dataset textvqa --indices 3 4 7 20 33 --outcome baseline-only

    # synthetic scenes with the toy embedder; PNG of every cycle, no window
    python -m gemma_vqa_agent.viz.inspect_viewer --embedder toy --test 10 --save-frames out/ --no-show

Keys (interactive window):

==========  ====================================================
→ / space   execute the next cognitive cycle
←           step back to the previous cycle (already executed)
e           execute to the end of this question
↓ / n       next question        ↑ / p   previous question
r           toggle the zoom/look targets overlay
s           save the current frame as a PNG
d           drop into the debugger (``self``, ``rec``, ``agent`` in scope)
q           quit
==========  ====================================================
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gemma_vqa_agent.core.agent import VQAConfig, VQALidaAgent  # noqa: E402
from gemma_vqa_agent.data.sources import add_dataset_args, load_samples  # noqa: E402
from gemma_vqa_agent.viz.debug_viewer import DebugSession, Viewer, describe  # noqa: E402
from gemma_vqa_agent.core.environment import VQAEnvironment  # noqa: E402
from gemma_vqa_agent.core.embedders import l2_normalize  # noqa: E402
from gemma_vqa_agent.eval.metrics import make_agent_embedder, sample_qtype  # noqa: E402
from gemma_vqa_agent.core.perception import DEFAULT_HYPOTHESIS_TEMPLATE  # noqa: E402
from gemma_vqa_agent.eval.baseline_textvqa import VIEWS  # noqa: E402
from gemma_vqa_agent.eval.baseline_textvqa import run as zero_shot  # noqa: E402

VIEW_LABELS = {"periphery": "96px", "fovea_res": "384px", "native": "native", "text_only": "text"}
OUTCOMES = ("both", "agent-only", "baseline-only", "neither")


def norm(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


# ======================================================================================
# Selection
# ======================================================================================

def select_indices(args) -> list[int]:
    """Test-set indices to inspect, in order, without duplicates."""
    if args.indices:
        return list(dict.fromkeys(args.indices))
    if args.questions:
        filters = []
        for w in args.where or []:
            if "=" not in w:
                raise SystemExit(f"--where expects column=value, got {w!r}")
            k, v = w.split("=", 1)
            filters.append((k.strip(), v.strip()))
        with open(args.questions) as f:
            rows = list(csv.DictReader(f))
        if rows and "index" not in rows[0]:
            raise SystemExit(f"{args.questions} has no 'index' column")
        for k, _ in filters:
            if rows and k not in rows[0]:
                raise SystemExit(f"--where {k}=…: {args.questions} has no column {k!r} (has {', '.join(rows[0])})")
        picked = [int(r["index"]) for r in rows if all(r[k] == v for k, v in filters)]
        if not picked:
            raise SystemExit("no rows of --questions match the --where filters")
        return list(dict.fromkeys(picked))
    return list(range(args.test))


# ======================================================================================
# Batch pass: agent outcome + zero-shot views for every selected question
# ======================================================================================

def make_config(args) -> VQAConfig:
    return VQAConfig(seed=args.seed, refractory_cycles=args.refractory, deliberation_level=args.deliberation,
                     support_gain=args.gain, max_cycles_per_episode=args.max_cycles)


def fresh_agent(embedder, args) -> VQALidaAgent:
    """A new agent; one per question so questions run in isolation."""
    return VQALidaAgent(embedder, make_config(args))


def run_agent(embedder, sample, args) -> dict:
    agent = fresh_agent(embedder, args)
    env = VQAEnvironment([sample])
    result = agent.run(env)[0]
    bounds = [tuple(t["bounds"]) for t in agent.trace]
    return {"answer": result["answer"], "correct": bool(result["correct"]), "cycles": len(agent.trace),
            "saccades": len(dict.fromkeys(bounds)) - 1, "timed_out": agent._timed_out}


def load_recorded(path: Path | None, checkpoint: int) -> dict[int, str]:
    """``index -> answer`` from an evaluate.py run (one seed), to check this run reproduces it."""
    if path is None:
        return {}
    with open(path / "episodes.csv") as f:
        return {int(r["index"]): r["answer"] for r in csv.DictReader(f) if int(r["checkpoint"]) == checkpoint}


def run_batch(embedder, samples: dict[int, object], args) -> list[dict]:
    """Agent and zero-shot results for every selected question, as one dict per question."""
    indices = list(samples)
    base_rows = zero_shot(embedder, [samples[i] for i in indices], args.periphery_px, args.fovea_px)
    recorded = load_recorded(args.agent_results, args.checkpoint)
    out = []
    for pos, i in enumerate(indices):
        s = samples[i]
        views = {r["view"]: r for r in base_rows if r["index"] == pos}
        agent = run_agent(embedder, s, args)
        b_ok = views[args.baseline_view]["correct"]
        outcome = ("both" if agent["correct"] and b_ok else "agent-only" if agent["correct"]
                   else "baseline-only" if b_ok else "neither")
        out.append({
            "index": i, "question": s.question, "truth": s.answer, "choices": list(s.choices),
            "qtype": sample_qtype(s), "agent": agent, "outcome": outcome,
            "zero_shot": {v: {"answer": r["answer"], "correct": r["correct"], "sims": json.loads(r["sims"])}
                          for v, r in views.items()},
            "recorded": recorded.get(i), "matches_recorded": (recorded.get(i) == agent["answer"]) if i in recorded else None,
        })
        print(f"  [{pos + 1}/{len(indices)}] #{i:<4} {outcome:<14} agent {agent['answer']!r:<22} "
              f"{args.baseline_view} {views[args.baseline_view]['answer']!r:<22} truth {s.answer!r}", flush=True)
    return out


def print_summary(items: list[dict], baseline_view: str):
    n = len(items)
    print(f"\n{n} questions   agent {sum(it['agent']['correct'] for it in items)}/{n}   "
          + "   ".join(f"{VIEW_LABELS[v]} {sum(it['zero_shot'][v]['correct'] for it in items)}/{n}" for v in VIEWS))
    counts = {o: sum(it["outcome"] == o for it in items) for o in OUTCOMES}
    print(f"agent vs {VIEW_LABELS[baseline_view]}: " + "   ".join(f"{o} {c}" for o, c in counts.items()))
    checked = [it for it in items if it["matches_recorded"] is not None]
    if checked:
        bad = [it["index"] for it in checked if not it["matches_recorded"]]
        print(f"reproduces the recorded evaluation answers: {len(checked) - len(bad)}/{len(checked)}"
              + (f"  (differs on #{', #'.join(map(str, bad))})" if bad else ""))


# ======================================================================================
# Window
# ======================================================================================

class InspectViewer(Viewer):
    """The debug viewer's panels plus a question list and an agent-vs-zero-shot comparison panel.

    Opening a question creates a fresh agent and :class:`DebugSession`; stepping forward
    executes real cognitive cycles, stepping back replays ones already executed.
    """

    def __init__(self, items: list[dict], samples: dict, embedder, args, save_dir: str | None = None):
        import matplotlib.pyplot as plt
        # dataset text is literal: TextVQA choices such as "$e080" must not be parsed as mathtext
        plt.rcParams["text.parse_math"] = False
        self.plt = plt
        self.items, self.samples, self.embedder, self.args = items, samples, embedder, args
        self.show_regions = not args.no_regions
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        self.fig = plt.figure(figsize=(19, 11))
        gs = self.fig.add_gridspec(2, 4, width_ratios=[1.2, 0.7, 0.7, 0.95], height_ratios=[1, 1.2],
                                   left=0.01, right=0.995, top=0.94, bottom=0.01, wspace=0.07, hspace=0.12)
        self.ax_scene = self.fig.add_subplot(gs[0, 0])
        self.ax_per = self.fig.add_subplot(gs[0, 1])
        self.ax_fov = self.fig.add_subplot(gs[0, 2])
        self.ax_list = self.fig.add_subplot(gs[0, 3])
        self.ax_csm = self.fig.add_subplot(gs[1, 0])
        self.ax_txt = self.fig.add_subplot(gs[1, 1:3])
        self.ax_cmp = self.fig.add_subplot(gs[1, 3])
        self.rec = None
        self.q = 0              # position in self.items
        self.records: list[dict] = []
        self.pos = -1           # position in self.records
        self.session: DebugSession | None = None
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    # -- execution -------------------------------------------------------------------
    def open_question(self, q: int):
        """Start question ``q`` in a fresh agent and execute its first cycle."""
        self.q = q % len(self.items)
        sample = self.samples[self.items[self.q]["index"]]
        self.session = DebugSession(fresh_agent(self.embedder, self.args), VQAEnvironment([sample]))
        self.records, self.pos = [], -1
        self.forward()

    def forward(self) -> bool:
        """Show the next cycle, executing it if it has not run yet. ``False`` once the question is answered."""
        if self.pos + 1 < len(self.records):
            self.pos += 1
        else:
            rec = self.session.step() if not self.session.done else None
            if rec is None:
                return False
            rec.pop("image", None)  # a full-size copy per cycle: keep one per question instead
            self.records.append(rec)
            self.pos = len(self.records) - 1
        self.draw(self.records[self.pos])
        return True

    def back(self):
        if self.pos > 0:
            self.pos -= 1
            self.draw(self.records[self.pos])

    def to_end(self):
        while self.forward():
            pass

    # -- drawing ---------------------------------------------------------------------
    def draw(self, rec: dict):
        item = self.items[self.q]
        rec = dict(rec, image=self.samples[item["index"]].image.convert("RGB"),
                   episode=self.q, n_episodes=len(self.items))
        rec.pop("previous_outcome", None)
        save_dir, self.save_dir = self.save_dir, None  # save after the extra panels are drawn
        super().draw(rec)
        self.save_dir = save_dir
        self.ax_txt.clear()
        self.ax_txt.set_axis_off()
        # the links line can list dozens of links; the CSM graph shows them all, so keep the text short
        lines = [ln[:190] + " … (all in the CSM graph)" if ln.startswith("  links (") and len(ln) > 190 else ln
                 for ln in describe(rec).split("\n")]
        text = "\n".join(textwrap.fill(line, 100, subsequent_indent="      ") if len(line) > 100 else line
                         for line in lines)
        self.ax_txt.text(0.0, 1.0, text, family="monospace", fontsize=8.3, va="top", ha="left",
                         transform=self.ax_txt.transAxes)
        winner = rec.get("winner")
        if winner:
            self.ax_txt.set_title(f"Conscious: {winner[0]}  ·  action: {(rec.get('selection') or {}).get('action', '—')}",
                                  fontsize=11, loc="left")
        self.ax_scene.set_title(self.ax_scene.get_title().replace("episode", "question"), fontsize=11)
        self.draw_list()
        self.draw_comparison(rec, item)
        self.fig.suptitle(f"#{item['index']} [{item['qtype']}]  {item['question']}   truth: {item['truth']!r}    "
                          f"(→ execute cycle · ← back · e end · ↓/↑ question · r · s · d · q)",
                          fontsize=11, y=0.99)
        self.fig.canvas.draw_idle()
        if self.save_dir:
            self.save()

    def draw_list(self):
        ax = self.ax_list
        ax.clear()
        ax.set_axis_off()
        mark = lambda ok: "✓" if ok else "✗"  # noqa: E731
        bv = VIEW_LABELS[self.args.baseline_view]
        lines = [f"QUESTIONS ({len(self.items)})   A = agent · B = zero-shot {bv}", ""]
        lo = max(0, min(self.q - 12, len(self.items) - 26))
        for k in range(lo, min(len(self.items), lo + 26)):
            it = self.items[k]
            rep = "" if it["matches_recorded"] in (None, True) else " ≠eval"
            lines.append(f"{'▶' if k == self.q else ' '} #{it['index']:<4} A{mark(it['agent']['correct'])} "
                         f"B{mark(it['zero_shot'][self.args.baseline_view]['correct'])}{rep:<6} "
                         f"{it['question'][:34]}")
        ax.text(0, 1, "\n".join(lines), family="monospace", fontsize=8.3, va="top", ha="left", transform=ax.transAxes)

    def draw_comparison(self, rec: dict, item: dict):
        """Per choice: cosine to each zero-shot view, to the current fovea (raw and question-aligned), and the agent's answer activation."""
        ax = self.ax_cmp
        ax.clear()
        ax.set_axis_off()
        choices = item["choices"]
        hyps = self.embedder.embed_texts([DEFAULT_HYPOTHESIS_TEMPLATE.format(question=item["question"], choice=c)
                                          for c in choices], kind="query")
        fovea_emb = self.embedder.embed_image(rec["fovea"])  # same pixels as the agent's: a cache hit
        # The cue support:fixation actually matches: the fixation aligned with the conscious question.
        cue = l2_normalize(fovea_emb + self.session.agent.perception.question_emb)
        cols = [(VIEW_LABELS[v], [item["zero_shot"][v]["sims"][c] for c in choices]) for v in VIEWS]
        cols.append(("fovea", list(map(float, hyps @ fovea_emb))))
        cols.append(("fov+q", list(map(float, hyps @ cue))))
        acts = rec.get("answers_after") or {}
        cols.append(("agent", [acts.get(c, 0.0) for c in choices]))
        w = max(10, min(18, max(len(c) for c in choices)))
        head = f"{'':2}{'choice':<{w}} " + " ".join(f"{name:>7}" for name, _ in cols)
        lines = ["COSINE(hypothesis, view) · agent = AnswerNode activation", "★ = column's pick", "", head]
        best = [int(np.argmax(vals)) if any(vals) else -1 for _, vals in cols]
        for i, c in enumerate(choices):
            truth = "✓" if norm(c) == norm(item["truth"]) else " "
            cells = " ".join(f"{vals[i]:>6.3f}{'★' if best[j] == i else ' '}" for j, (_, vals) in enumerate(cols))
            lines.append(f"{truth} {c[:w]:<{w}} {cells}")
        a = item["agent"]
        lines += ["", "final answers on this question:",
                  f"  agent      {a['answer']!r} {'✓' if a['correct'] else '✗'}  ({a['cycles']} cycles, "
                  f"{a['saccades']} saccades{', timed out' if a['timed_out'] else ''})"]
        for v in VIEWS:
            z = item["zero_shot"][v]
            lines.append(f"  {VIEW_LABELS[v]:<10} {z['answer']!r} {'✓' if z['correct'] else '✗'}")
        if item["recorded"] is not None:
            lines.append(f"  eval run   {item['recorded']!r} "
                         f"{'(same)' if item['matches_recorded'] else '(DIFFERENT from this run)'}")
        lines += ["", f"outcome: {item['outcome']} (agent vs {VIEW_LABELS[self.args.baseline_view]})"]
        ax.text(0, 1, "\n".join(lines), family="monospace", fontsize=8.3, va="top", ha="left", transform=ax.transAxes)

    def save(self):
        item = self.items[self.q]
        path = (self.save_dir or Path(".")) / f"q{item['index']:04d}_cycle{self.records[self.pos]['cycle']:02d}.png"
        self.fig.savefig(path, dpi=100)
        return path

    # -- control ---------------------------------------------------------------------
    def on_key(self, event):
        if event.key in ("right", " ", "enter"):
            self.forward()
        elif event.key == "left":
            self.back()
        elif event.key == "e":
            self.to_end()
        elif event.key in ("down", "n"):
            self.open_question(self.q + 1)
        elif event.key in ("up", "p"):
            self.open_question(self.q - 1)
        elif event.key == "r":
            self.show_regions = not self.show_regions
            self.draw(self.records[self.pos])
        elif event.key == "s":
            print("saved", self.save())
        elif event.key == "d":
            rec, agent = self.records[self.pos], self.session.agent  # noqa: F841
            print("debugger: `self`, `rec`, `agent` are in scope; `c` to return to the viewer")
            breakpoint()
        elif event.key == "q":
            self.plt.close(self.fig)

    def run(self, auto: float | None = None):
        self.open_question(0)
        self.plt.show(block=True)

    def write_all(self) -> int:
        """Execute every question to the end, saving every cycle (for ``--no-show``)."""
        n = 0
        for q in range(len(self.items)):
            self.open_question(q)
            n += 1
            while self.forward():
                n += 1
        return n


# ======================================================================================
# CLI
# ======================================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_dataset_args(ap)
    g = ap.add_argument_group("which questions")
    g.add_argument("--test", type=int, default=100, help="size of the test set the indices refer to")
    g.add_argument("--seed", type=int, default=0, help="evaluation seed (TextVQA: which choices; synthetic: which scenes)")
    g.add_argument("--indices", type=int, nargs="+", help="test-set indices to inspect")
    g.add_argument("--questions", type=Path, help="CSV with an 'index' column (e.g. an episodes.csv)")
    g.add_argument("--where", action="append", metavar="COLUMN=VALUE", help="keep --questions rows with this value")
    g.add_argument("--outcome", nargs="+", choices=OUTCOMES,
                   help="after running, keep only these agent-vs-baseline outcomes")
    g.add_argument("--baseline-view", default="fovea_res", choices=VIEWS, help="the zero-shot view outcomes refer to")
    g.add_argument("--agent-results", type=Path, help="evaluate.py output dir: check answers match its run")
    g.add_argument("--checkpoint", type=int, default=0, help="checkpoint of --agent-results to compare with")
    g = ap.add_argument_group("agent and embedder")
    g.add_argument("--embedder", default="ollama", choices=["ollama", "toy"])
    g.add_argument("--ollama-model", default="embeddinggemma-2:740m")
    g.add_argument("--toy-acuity", type=float, default=0.02)
    g.add_argument("--no-cache", dest="cache", action="store_false")
    g.add_argument("--refractory", type=int, default=VQAConfig.refractory_cycles)
    g.add_argument("--deliberation", type=float, default=VQAConfig.deliberation_level)
    g.add_argument("--gain", type=float, default=VQAConfig.support_gain)
    g.add_argument("--max-cycles", type=int, default=VQAConfig.max_cycles_per_episode)
    g.add_argument("--periphery-px", type=int, default=96)
    g.add_argument("--fovea-px", type=int, default=384)
    g = ap.add_argument_group("display")
    g.add_argument("--no-regions", action="store_true", help="start with the zoom/look targets overlay hidden")
    g.add_argument("--save-frames", default=None, help="also write a PNG per cycle into this directory")
    g.add_argument("--no-show", action="store_true", help="no window: execute everything and write --save-frames")
    g.add_argument("--save-summary", type=Path, help="write the batch results (one JSON object per question)")
    args = ap.parse_args(argv)
    if args.no_show and not args.save_frames:
        ap.error("--no-show needs --save-frames")
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    indices = select_indices(args)
    n_needed = max(indices) + 1
    if n_needed > args.test:
        args.test = n_needed
    test = load_samples(args.dataset, "test", args.test, args.seed, args)
    missing = [i for i in indices if i >= len(test)]
    if missing:
        raise SystemExit(f"the {args.dataset} test set has {len(test)} questions; no index {missing}")
    samples = {i: test[i] for i in indices}
    embedder = make_agent_embedder(args)
    print(f"Running {len(samples)} {args.dataset} questions (seed {args.seed}) through the agent and zero-shot views")
    items = run_batch(embedder, samples, args)
    print_summary(items, args.baseline_view)
    if args.outcome:
        items = [it for it in items if it["outcome"] in args.outcome]
        print(f"--outcome {' '.join(args.outcome)}: {len(items)} questions to inspect")
        if not items:
            return items
    if args.save_summary:
        args.save_summary.write_text("\n".join(json.dumps(it) for it in items) + "\n")
        print(f"wrote {args.save_summary}")
    if hasattr(embedder, "hits"):
        print(f"embedding cache: {embedder.hits} hits, {embedder.misses} misses")

    viewer = InspectViewer(items, samples, embedder, args, save_dir=args.save_frames)
    if args.no_show:
        print(f"wrote {viewer.write_all()} frames to {args.save_frames}")
    else:
        viewer.run()
    return items


if __name__ == "__main__":
    main()
