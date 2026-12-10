"""Step through a trained VQA agent's cognitive cycles with rendered vision.

Trains a :class:`~gemma_vqa_agent.agent.VQALidaAgent` for ``--train`` episodes,
then runs it on ``--episodes`` held-out questions one cognitive cycle at a time.
Each frame shows:

* **the scene** with the *peripheral* field (the whole image, dashed cyan), the
  fovea's current bounds (orange), its earlier bounds (faded orange), the
  dorsal-stream targets (*zoom* sub-windows of the fovea in blue, *look* regions
  of the periphery in teal; darker = more question-relevant), and the next eye
  movement (magenta arrow);
* **the periphery and fovea exactly as the agent receives them** (96 px and
  384 px images);
* **the cycle's internals:** CSM activations, each attention codelet's coalition
  or refractory state, the broadcast, how procedural memory chose the action,
  the action's effect (``support`` arithmetic or saccade ranking), and the
  command sent to the environment.

The viewer only *observes*. It wraps the codelets, the workspace competition
and procedural selection, and calls the real ``agent.step``, so what you see is
what the agent does.

Usage, from the repository root::

    python -m gemma_vqa_agent.debug_viewer --train 200 --episodes 10
    python -m gemma_vqa_agent.debug_viewer --train 0                    # untrained agent
    python -m gemma_vqa_agent.debug_viewer --train 200 --learn          # keep learning while viewing
    python -m gemma_vqa_agent.debug_viewer --train 50 --save-frames out/ --no-show   # PNG per cycle

Keys (interactive window):

==========  ====================================================
→ / space   next cognitive cycle
e           run to the end of the current episode
r           toggle the zoom/look targets overlay
s           save the current frame as a PNG
d           drop into the debugger (``session``, ``rec``, ``agent`` in scope)
q           quit
==========  ====================================================

For scripted debugging, use :class:`DebugSession` directly::

    from gemma_vqa_agent.debug_viewer import DebugSession
    session = DebugSession.trained(train=100)
    rec = session.step()          # one cycle; rec is a plain dict
    rec["selection"], rec["effect"], session.agent.csm.get_all_nodes()

Note: runs are not exactly reproducible across processes. The CSM stores
nodes in a ``set``, whose order (and so tie-breaking) depends on memory
addresses.
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lidapy.internal_actions import is_internal  # noqa: E402
from lidapy.ps import Behavior, SchemeUnit  # noqa: E402

from gemma_vqa_agent.actions import latest_fixation  # noqa: E402
from gemma_vqa_agent.agent import VQAConfig, VQALidaAgent  # noqa: E402
from gemma_vqa_agent.embedders import make_embedder  # noqa: E402
from gemma_vqa_agent.environment import FULL_VIEW, VQAEnvironment, synthetic_samples  # noqa: E402
from gemma_vqa_agent.nodes import (AnswerNode, FixationNode, HypothesisNode, PeripheryNode,  # noqa: E402
                                   QuestionNode, RegionNode)


def label(n) -> str:
    """Short human-readable name of a node."""
    if isinstance(n, QuestionNode):
        return "question"
    if isinstance(n, PeripheryNode):
        return "periphery"
    if isinstance(n, FixationNode):
        return f"fixation#{n.meta['cycle']}"
    if isinstance(n, AnswerNode):
        return f"ANSWER:{n.answer}"
    if isinstance(n, HypothesisNode):
        return f"hyp:{n.answer}"
    if isinstance(n, RegionNode):
        return "region"
    return str(n.content)


def node_kind(n) -> str:
    """Colour group of a node, a key of :data:`COLORS`."""
    if isinstance(n, AnswerNode):
        return "answer"
    if isinstance(n, HypothesisNode):
        return "hypothesis"
    if isinstance(n, FixationNode):
        return "fixation"
    if isinstance(n, PeripheryNode):
        return "scene"
    if isinstance(n, QuestionNode):
        return "question"
    return "other"


def csm_snapshot(nodes) -> dict:
    """Every CSM node and every link between them, as plain data.

    Returns ``{"nodes": [(label, activation, kind)], "links": [(label_a, label_b, strength, a_in, b_in)]}``.
    Labels are made unique (``#2``, ``#3`` … on repeats) so links can name their endpoints. Each link is
    listed once; ``a_in``/``b_in`` say whether an endpoint is itself in the CSM (a link to a node outside
    it would mean ``unlink_node`` missed one).
    """
    nodes = list(nodes)
    names, seen = {}, {}
    for n in nodes:
        base = label(n)
        seen[base] = seen.get(base, 0) + 1
        names[id(n)] = base if seen[base] == 1 else f"{base}#{seen[base]}"
    in_csm = set(names)
    links, done = [], set()
    for n in nodes:
        for link in n.links:
            if link.key in done:
                continue
            done.add(link.key)
            ends = [e for e in link.nodes]
            for e in ends:
                names.setdefault(id(e), label(e) + "†")
            a, b = ends[0], ends[-1]
            links.append((names[id(a)], names[id(b)], float(link.strength), id(a) in in_csm, id(b) in in_csm))
    return {"nodes": [(names[id(n)], float(n.activation), node_kind(n)) for n in nodes], "links": links}


def answers(nodes) -> dict[str, float]:
    """Activation of every AnswerNode among ``nodes``."""
    return {n.answer: float(n.activation) for n in nodes if isinstance(n, AnswerNode)}


# ======================================================================================
# Observation
# ======================================================================================

class CycleProbe:
    """Wraps an agent's attention codelets, workspace and procedural memory to record each cycle.

    After ``agent.step``, :attr:`rec` holds everything that happened in that cycle.
    """

    def __init__(self, agent: VQALidaAgent):
        self.agent = agent
        self.rec: dict = {}
        for codelet in agent.gw.attention_codelets:
            codelet.run = self._wrap_codelet(codelet, codelet.run)
        gw = agent.gw
        gw_run, competition = gw.run, gw.competition

        def run(csm):
            self.rec["csm"] = csm_snapshot(csm.get_all_nodes())
            return gw_run(csm)

        def compete():
            self.rec["pool"] = [(c.attention_codelet.name, float(c.activation)) for c in gw.coalitions]
            winner = competition()
            if winner is not None:
                self.rec["winner"] = (winner.attention_codelet.name, float(winner.activation),
                                      [label(n) for n in winner.get_nodes()])
            return winner

        gw.run, gw.competition = run, compete
        ps = agent.procedural_system
        ps_run = ps.run

        def observed_run(coalition):
            nodes = list(coalition.get_nodes())
            active_before = ps.acs.active_behavior
            scored = sorted(((scheme.get_context_match_score(coalition), scheme) for scheme in ps.pm.schemes),
                            key=lambda x: -x[0])
            self.rec["answers_before"] = answers(agent.csm.get_all_nodes())
            behavior = ps_run(coalition)
            action = behavior.find_action(coalition) if behavior is not None else None
            continued = behavior is not None and behavior is active_before and behavior.position > 0
            path = "stream (continued)" if continued else "behavior selected"
            self.rec["selection"] = {
                "path": path, "action": getattr(action, "name", None),
                "stream": [a.name for a in behavior.stream] if behavior is not None and len(behavior.stream) > 1 else None,
                "stream_pos": behavior.position + 1 if behavior is not None else None,
                "top": [(round(sc, 3), "innate" if isinstance(s, SchemeUnit) else "learned",
                         " → ".join(a.name for a in Behavior._flatten(s.action_stream)), round(s.base_activation, 3))
                        for sc, s in scored[:4]]}
            if action is not None:
                self.rec["effect"] = self._explain(action, nodes)
            return behavior

        ps.run = observed_run

    def _wrap_codelet(self, codelet, run):
        def wrapped(csm):
            before = codelet.refractory
            coalitions = run(csm)
            entry = {"name": codelet.name, "refractory": before, "codelet_a": codelet.activation}
            entries = [dict(entry, a=float(c.activation),
                            members=[(label(n), float(n.activation)) for n in c.get_nodes()])
                       for c in coalitions] or [entry]
            self.rec.setdefault("codelets", []).extend(entries)
            return coalitions
        return wrapped

    def _explain(self, action, broadcast) -> dict:
        """Recompute, for display, what the selected action is about to do (same formulas as ``actions.py``)."""
        agent, cfg = self.agent, self.agent.config
        if not is_internal(action):
            kind = action.name.split(":")[0]
            if kind not in ("zoom", "look"):
                return {"kind": "motor"}
            source = "fovea" if kind == "zoom" else "periphery"
            cls = QuestionNode if action.name.endswith(":question") else HypothesisNode
            cues = [n.features for n in broadcast if isinstance(n, cls)]
            targets = [r for r in agent.perception.dorsal_update() if r.source == source]
            ranked = sorted(((max(float(c @ r.features) for c in cues), r.box) for r in targets),
                            key=lambda x: -x[0]) if cues else []
            top = ranked[0][0] if ranked else None
            return {"kind": kind, "candidates": len(ranked), "ranked": ranked[:5],
                    "ties": sum(1 for s, _ in ranked if top is not None and abs(s - top) < 1e-9)}
        cue = None
        if action.name == "support:fixation":
            g = latest_fixation(broadcast)
            cue = None if g is None else (g.features, g.activation, label(g))
        elif action.name == "support:periphery":
            p = [n for n in broadcast if isinstance(n, PeripheryNode)]
            cue = (p[0].features, p[0].activation, "periphery") if p else None
        elif action.name == "support:situation":
            gs = agent.conscious.fixations()
            if gs:
                emb = agent.embedder.embed_composite(agent.perception.question, image_embeddings=[g.features for g in gs])
                cue = (emb, float(np.mean([g.activation for g in gs])), "question+" + "+".join(label(g) for g in gs))
        if cue is None:
            return {"kind": "internal", "note": "cue not in the broadcast → no effect"}
        f, strength, name = cue
        hyps = [n for n in agent.csm.get_all_nodes() if isinstance(n, HypothesisNode)]
        temperature = cfg.temperature if cfg.temperature is not None else agent.embedder.default_temperature
        sims = np.array([float(f @ h.features) for h in hyps])
        p = np.exp((sims - sims.max()) / temperature)
        p /= p.sum()
        k, K = int(p.argmax()), len(hyps)
        inc = strength * cfg.support_gain * (p[k] - 1 / K) * K / (K - 1)
        return {"kind": "support", "cue": name, "cue_a": strength, "tau": temperature, "gain": cfg.support_gain,
                "hyps": [(h.answer, s, pp) for h, s, pp in zip(hyps, sims, p)], "best": hyps[k].answer,
                "p_best": float(p[k]), "K": K, "inc": float(inc)}


class DebugSession:
    """An agent and an environment that can be advanced one cognitive cycle at a time.

    Args:
        agent: The agent to observe (its procedural memory is kept as is).
        env: The environment to run it in.
        learn: Whether procedural learning stays on while viewing.
    """

    def __init__(self, agent: VQALidaAgent, env: VQAEnvironment, learn: bool = False):
        self.agent, self.env = agent, env
        self.probe = CycleProbe(agent)
        ps = agent.procedural_system
        ps.learning = ps.pm.learning = learn
        ps.pm.decaying = learn
        agent.episode = None
        self._commands = None
        self.past_bounds: list = []        # the fovea's bounds this episode, in order
        self.last_outcome: dict | None = None
        self.history: list[dict] = []

    @classmethod
    def trained(cls, train: int = 200, episodes: int = 10, seed: int = 0, embedder: str = "toy",
                acuity: float = 0.02, learn: bool = False, config: VQAConfig | None = None, verbose: bool = True):
        """Build an agent, train it on ``train`` synthetic episodes, and return a session on held-out ones."""
        emb = make_embedder("toy", min_blob_fraction=acuity) if embedder == "toy" else make_embedder(embedder, cache=True)
        agent = VQALidaAgent(emb, config or VQAConfig(seed=seed))
        if train:
            env = VQAEnvironment(synthetic_samples(train, seed=seed))
            agent.run(env, learn=True)
            if verbose:
                print(f"[train] {train} episodes, accuracy {env.accuracy():.3f}, "
                      f"{len(agent.procedural_system.pm.schemes)} schemes")
        agent.trace.clear()
        return cls(agent, VQAEnvironment(synthetic_samples(episodes, seed=seed + 10_000)), learn=learn)

    @property
    def done(self) -> bool:
        return self.env.done

    def step(self) -> dict | None:
        """Run one cognitive cycle and return its record (``None`` once every episode is answered)."""
        if self.env.done:
            return None
        sample_before = self.env.current
        stimuli = self.env.execute(motor_commands=self._commands)
        if stimuli.get("feedback"):
            self.last_outcome = stimuli["feedback"]
        if stimuli.get("done"):
            self.agent.step(stimuli)
            return None
        if stimuli["episode"] != self.agent.episode:
            self.past_bounds = []
            sample_before = self.env.current
        bounds = tuple(stimuli["bounds"])
        if bounds not in self.past_bounds:
            self.past_bounds.append(bounds)
        self.probe.rec = {}
        commands = self.agent.step(stimuli)
        self._commands = commands
        rec = dict(self.probe.rec)
        csm_nodes = self.agent.csm.get_all_nodes()
        rec.update(
            episode=stimuli["episode"], n_episodes=len(self.env.samples), cycle=self.agent._cycles,
            question=stimuli["question"], choices=stimuli["choices"], truth=sample_before.answer,
            bounds=bounds, past_bounds=list(self.past_bounds), image=sample_before.image.convert("RGB"),
            fovea=stimuli["fovea"], periphery=stimuli["periphery"], commands=commands,
            answers_after=answers(csm_nodes), timeout=self.agent._timed_out,
            targets=[(r.source, r.box, float(r.activation)) for r in self.agent.perception.dorsal_update()],
            conscious=[label(g) for g in self.agent.conscious.fixations()],
            previous_outcome=self.last_outcome)
        if commands and commands.get("answer") is not None:
            rec["answer_correct"] = commands["answer"].strip().lower() == (sample_before.answer or "").strip().lower()
        self.last_outcome = None
        self.history.append({k: v for k, v in rec.items() if k not in ("image", "fovea", "periphery")})
        return rec


# ======================================================================================
# Rendering
# ======================================================================================

COLORS = {"scene": "#1e8a7a", "fixation": "#2f6fd0", "integration": "#7a4fc4", "hypothesis": "#b8418a",
          "answer": "#d9711c", "question": "#5f6b7a", "other": "#999999"}


def describe(rec: dict) -> str:
    """The cycle's internals as monospaced text."""
    L = []
    prev = rec.get("previous_outcome")
    if prev:
        L.append(f"previous episode: answered {prev['answer']!r} → {'CORRECT' if prev['correct'] else 'WRONG'}"
                 f" (truth {prev['ground_truth']!r})")
    L.append(f"episode {rec['episode'] + 1}/{rec['n_episodes']}   cycle {rec['cycle']}   fovea bounds "
             f"({', '.join(f'{v:.3g}' for v in rec['bounds'])})")
    L.append(f"Q: {rec['question']}   choices: {', '.join(rec['choices'])}   truth: {rec['truth']}")
    L.append("")
    csm = rec.get("csm") or {"nodes": [], "links": []}
    L.append(f"CSM at competition ({len(csm['nodes'])} nodes): "
             + "  ".join(f"{n}={a:.2f}" for n, a, _ in csm["nodes"]))
    L.append(f"  links ({len(csm['links'])}): "
             + ("  ".join(f"{a}↔{b} {s:+.2f}" for a, b, s, *_ in csm["links"]) or "—"))
    L.append("")
    L.append("ATTENTION CODELETS (coalition = mean node activation × codelet activation)")
    for c in rec.get("codelets", []):
        if c["refractory"] > 0:
            s = f"refractory ({c['refractory']} left)"
        elif "a" not in c:
            s = "nothing to attend to"
        else:
            s = f"{c['a']:.3f} = mean[{', '.join(f'{n} {a:.2f}' for n, a in c['members'])}] × {c['codelet_a']}"
        win = rec.get("winner", (None,))[0] == c["name"]
        L.append(f"  {'►' if win else ' '} {c['name']:<11} {s}")
    stale = [(n, a) for n, a in rec.get("pool", []) if not any(c.get("a") == a and c["name"] == n
                                                             for c in rec.get("codelets", []))]
    if stale:
        groups: dict[str, list[float]] = {}
        for n, a in stale:
            groups.setdefault(n, []).append(a)
        L.append("    older coalitions still in the workspace: " + ", ".join(
            f"{n} {a[0]:.3f}" if len(a) == 1 else f"{n} ×{len(a)} ({min(a):.3f}–{max(a):.3f})"
            for n, a in groups.items()))
    if "winner" in rec:
        name, a, nodes = rec["winner"]
        L.append(f"  BROADCAST: {name} ({a:.3f}) → [{', '.join(nodes)}]")
    else:
        L.append("  BROADCAST: nothing (every codelet refractory or empty)")
    L.append(f"  conscious fixations so far: {', '.join(rec['conscious']) or '—'}")
    L.append("")
    sel = rec.get("selection")
    if sel:
        L.append(f"PROCEDURAL SYSTEM: {sel['path']} → {sel['action']}")
        if sel["stream"]:
            steps = [("[" + a + "]") if i == sel["stream_pos"] - 1 else a for i, a in enumerate(sel["stream"])]
            L.append("  stream: " + " → ".join(steps))
        L.append("  top schemes (context match, base activation):")
        for sc, kind, act, b in sel["top"]:
            L.append(f"    {sc:.3f}  base {b:.3f}  {kind:<7} {act[:70]}")
    eff = rec.get("effect") or {}
    if eff.get("kind") == "support":
        L.append("")
        L.append(f"SUPPORT  cue {eff['cue']} (activation {eff['cue_a']:.3f}), τ = {eff['tau']}")
        L.append("  " + "   ".join(f"{h}: cos {s:.3f} p {p:.3f}" for h, s, p in eff["hyps"]))
        L.append(f"  inc = {eff['cue_a']:.3f} × {eff['gain']} × ({eff['p_best']:.3f} − 1/{eff['K']}) × "
                 f"{eff['K']}/{eff['K'] - 1} = {eff['inc']:.3f}  → '{eff['best']}'")
    elif eff.get("kind") in ("zoom", "look"):
        L.append("")
        what = "sub-windows of the fovea" if eff["kind"] == "zoom" else "regions of the periphery"
        L.append(f"{eff['kind'].upper()}  {eff['candidates']} {what}, {eff['ties']} tied at the top score")
        for s, b in eff["ranked"][:3]:
            L.append(f"  {s:.3f}  ({', '.join(f'{v:.3g}' for v in b)})")
    elif eff.get("note"):
        L.append("")
        L.append(f"ACTION: {eff['note']}")
    L.append("")
    L.append(f"answers before action: {rec.get('answers_before') or {}}   after: "
             f"{ {k: round(v, 3) for k, v in rec['answers_after'].items()} or {} }")
    cmd = rec["commands"]
    if cmd and cmd.get("eye") is not None:
        cmd = {"eye": "(" + ", ".join(f"{v:.3g}" for v in cmd["eye"]) + ")"}
    tail = ""
    if cmd and cmd.get("answer") is not None:
        tail = f"   ({'CORRECT' if rec.get('answer_correct') else 'WRONG'}{', forced by cycle cap' if rec['timeout'] else ''})"
    L.append(f"TO ENVIRONMENT: {cmd if cmd else 'nothing (internal action / no-op)'}{tail}")
    return "\n".join(L)


class Viewer:
    """Matplotlib window (or PNG writer) for a :class:`DebugSession`."""

    def __init__(self, session: DebugSession, show_regions: bool = True, save_dir: str | None = None):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.session = session
        self.show_regions = show_regions
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        self.fig = plt.figure(figsize=(16, 10.5))
        gs = self.fig.add_gridspec(2, 3, width_ratios=[1.25, 0.8, 0.8], height_ratios=[1, 1.25],
                                   left=0.02, right=0.99, top=0.93, bottom=0.02, wspace=0.08, hspace=0.14)
        self.ax_scene = self.fig.add_subplot(gs[0, 0])
        self.ax_csm = self.fig.add_subplot(gs[1, 0])
        self.ax_per = self.fig.add_subplot(gs[0, 1])
        self.ax_fov = self.fig.add_subplot(gs[0, 2])
        self.ax_txt = self.fig.add_subplot(gs[1, 1:])
        self.rec = None
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    # -- drawing ---------------------------------------------------------------------
    def draw(self, rec: dict):
        from matplotlib.patches import FancyArrowPatch, Rectangle
        self.rec = rec
        for ax in (self.ax_scene, self.ax_csm, self.ax_per, self.ax_fov, self.ax_txt):
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        self.draw_csm(rec)
        img = rec["image"]
        W, H = img.size
        ax = self.ax_scene
        ax.imshow(img)

        def rect(b, **kw):
            ax.add_patch(Rectangle((b[0] * W, b[1] * H), (b[2] - b[0]) * W, (b[3] - b[1]) * H, fill=False, **kw))

        if self.show_regions:
            for source, color, ls in (("periphery", "#17a2b8", (0, (4, 3))), ("fovea", "#2f6fd0", "-")):
                ts = [(b, a) for src, b, a in rec["targets"] if src == source]
                if not ts:
                    continue
                acts = np.array([a for _, a in ts])
                lo, hi = acts.min(), acts.max()
                for b, a in ts:
                    t = 0.5 if hi == lo else (a - lo) / (hi - lo)
                    rect(b, edgecolor=color, lw=0.9, ls=ls, alpha=0.15 + 0.6 * t)
        rect(FULL_VIEW, edgecolor="#17a2b8", lw=2.5, ls="--")
        ax.text(6, H - 8, "periphery: whole view @ 96 px · teal = look targets · blue = zoom targets",
                color="#17a2b8", fontsize=9, va="bottom", bbox=dict(facecolor="white", alpha=0.7, lw=0))
        for i, b in enumerate(rec["past_bounds"][:-1] if rec["past_bounds"] else []):
            if tuple(b) != tuple(rec["bounds"]):
                rect(b, edgecolor="#d9711c", lw=1.2, alpha=0.45)
                ax.text(b[0] * W + 3, b[1] * H + 12, f"F{i + 1}", color="#d9711c", alpha=0.7, fontsize=8)
        fx = rec["bounds"]
        rect(fx, edgecolor="#d9711c", lw=3)
        ax.text(fx[0] * W + 4, fx[1] * H + 16, "fovea", color="white", fontsize=9, fontweight="bold",
                bbox=dict(facecolor="#d9711c", alpha=0.9, lw=0, pad=1.5))
        cmd = rec["commands"] or {}
        if cmd.get("eye"):
            nb = cmd["eye"]
            rect(nb, edgecolor="#c2185b", lw=2.2, ls=":")
            c0 = ((fx[0] + fx[2]) / 2 * W, (fx[1] + fx[3]) / 2 * H)
            c1 = ((nb[0] + nb[2]) / 2 * W, (nb[1] + nb[3]) / 2 * H)
            if np.hypot(c1[0] - c0[0], c1[1] - c0[1]) > 3:
                ax.add_patch(FancyArrowPatch(c0, c1, arrowstyle="-|>", mutation_scale=18, color="#c2185b", lw=2))
        title = f"Scene ({W}×{H}) · episode {rec['episode'] + 1}/{rec['n_episodes']} · cycle {rec['cycle']}"
        if cmd.get("answer") is not None:
            ok = rec.get("answer_correct")
            title += f" · ANSWER '{cmd['answer']}' {'✓' if ok else '✗'}"
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)

        self.ax_per.imshow(rec["periphery"], interpolation="nearest")
        emb = self.session.agent.embedder
        acuity = getattr(emb, "min_blob_fraction", 0)
        note = f"\n(toy embedder ignores blobs < {acuity:.0%} of the view)" if acuity else ""
        self.ax_per.set_title(f"Periphery as received ({rec['periphery'].size[0]} px){note}", fontsize=10)
        self.ax_fov.imshow(rec["fovea"], interpolation="nearest")
        b = rec["bounds"]
        self.ax_fov.set_title(f"Fovea as received ({rec['fovea'].size[0]} px), window "
                              f"{b[2] - b[0]:.3g} × image", fontsize=10)
        winner = rec.get("winner")
        for a in (self.ax_per, self.ax_fov):
            for s in a.spines.values():
                s.set_edgecolor("#cccccc")
        if winner:
            self.ax_txt.set_title(f"Conscious: {winner[0]}  ·  action: {rec.get('selection', {}).get('action', '—')}",
                                  fontsize=11, color=COLORS.get(winner[0], "black"), loc="left")
        text = "\n".join(textwrap.fill(line, 95, subsequent_indent="      ") if len(line) > 95 else line
                         for line in describe(rec).split("\n"))
        self.ax_txt.text(0.0, 1.0, text, family="monospace", fontsize=9, va="top", ha="left",
                         transform=self.ax_txt.transAxes)
        for s in self.ax_txt.spines.values():
            s.set_visible(False)
        self.fig.suptitle("→/space next cycle · e end of episode · r targets · s save · d debugger · q quit",
                          fontsize=9, color="#777777", y=0.995)
        self.fig.canvas.draw_idle()
        if self.save_dir:
            self.save()

    def draw_csm(self, rec: dict):
        """Every CSM node (fill = activation, colour = kind) and every link (width and label = strength)."""
        ax = self.ax_csm
        csm = rec.get("csm") or {"nodes": [], "links": []}
        nodes, links = csm["nodes"], csm["links"]
        for s in ax.spines.values():
            s.set_edgecolor("#cccccc")
        ax.set_title(f"CSM at competition: {len(nodes)} nodes, {len(links)} links\n"
                     f"fill = activation · edge label = link strength · black ring = broadcast", fontsize=10)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.45, 1.55)
        if not nodes:
            ax.text(0, 0, "empty", ha="center", va="center", color="#999999")
            return
        # Circle layout, grouped by kind so related nodes sit together.
        order = ["question", "scene", "fixation", "hypothesis", "answer", "other"]
        ranked = sorted(nodes, key=lambda n: order.index(n[2]) if n[2] in order else len(order))
        pos = {}
        for i, (name, _, _) in enumerate(ranked):
            t = np.pi / 2 - 2 * np.pi * i / len(ranked)
            pos[name] = (np.cos(t), np.sin(t))
        for a, b, s, a_in, b_in in links:
            for end in (a, b):  # endpoints outside the CSM (should not happen): put them outside the circle
                if end not in pos:
                    pos[end] = (1.35 * np.cos(len(pos)), 1.15 * np.sin(len(pos)))
            (x0, y0), (x1, y1) = pos[a], pos[b]
            color = "#2e7d32" if s >= 0 else "#c62828"
            ls = "-" if a_in and b_in else ":"
            ax.plot([x0, x1], [y0, y1], color=color, lw=0.6 + 3.0 * min(abs(s), 1.0), ls=ls, alpha=0.75, zorder=1)
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{s:+.2f}", fontsize=8, ha="center", va="center", color=color,
                    zorder=3, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8))
        winner = set(rec.get("winner", (None, None, []))[2])
        for name, a, kind in nodes:
            x, y = pos[name]
            color = COLORS.get(kind, "#999999")
            ax.scatter([x], [y], s=650, facecolor="white", edgecolor=color, lw=1.5, zorder=4)
            ax.scatter([x], [y], s=650, color=color, alpha=float(np.clip(a, 0.0, 1.0)), lw=0, zorder=5)
            if name in winner:
                ax.scatter([x], [y], s=1050, facecolor="none", edgecolor="black", lw=2, zorder=6)
            ax.text(x * 1.3, y * 1.27, f"{name}\n{a:.2f}", fontsize=8, ha="center", va="center", zorder=7)

    def save(self):
        rec = self.rec
        path = (self.save_dir or Path(".")) / f"ep{rec['episode']:03d}_cycle{rec['cycle']:02d}.png"
        self.fig.savefig(path, dpi=110)
        return path

    # -- control ---------------------------------------------------------------------
    def advance(self) -> bool:
        rec = self.session.step()
        if rec is None:
            env = self.session.env
            print(f"[done] {len(env.results)} episodes, accuracy {env.accuracy():.3f}")
            return False
        self.draw(rec)
        return True

    def to_episode_end(self):
        ep = self.rec["episode"] if self.rec else None
        while True:
            rec = self.session.step()
            if rec is None:
                return self.advance()
            self.rec = rec
            if rec["episode"] != ep or (rec["commands"] or {}).get("answer") is not None:
                break
        self.draw(rec)

    def on_key(self, event):
        if event.key in ("right", " ", "enter"):
            if not self.advance():
                self.plt.close(self.fig)
        elif event.key == "e":
            self.to_episode_end()
        elif event.key == "r":
            self.show_regions = not self.show_regions
            if self.rec:
                self.draw(self.rec)
        elif event.key == "s" and self.rec:
            print("saved", self.save())
        elif event.key == "d":
            session, rec, agent = self.session, self.rec, self.session.agent  # noqa: F841
            print("debugger: `session`, `rec`, `agent` are in scope; `c` to return to the viewer")
            breakpoint()
        elif event.key == "q":
            self.plt.close(self.fig)

    def run(self, auto: float | None = None):
        """Show the window. With ``auto`` seconds, advance automatically."""
        if not self.advance():
            return
        if auto:
            while self.plt.fignum_exists(self.fig.number):
                self.plt.pause(auto)
                if not self.advance():
                    break
        # block=True: under a debugger (debugpy/pydevd) matplotlib is switched to interactive mode,
        # where a bare show() returns at once and the script would exit after the first cycle.
        self.plt.show(block=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--train", type=int, default=0, help="training episodes before viewing (0 = untrained)")
    ap.add_argument("--episodes", type=int, default=10, help="held-out episodes to step through")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embedder", choices=["toy", "ollama"], default="ollama",
                    help="ollama uses EmbeddingGemma 2 on a local Ollama server (keep --train small)")
    ap.add_argument("--toy-acuity", type=float, default=0.02, help="toy: min view fraction a blob must cover")
    ap.add_argument("--learn", action="store_true", help="keep procedural learning on while viewing")
    ap.add_argument("--refractory", type=int, default=VQAConfig.refractory_cycles)
    ap.add_argument("--deliberation", type=float, default=VQAConfig.deliberation_level)
    ap.add_argument("--gain", type=float, default=VQAConfig.support_gain)
    ap.add_argument("--max-cycles", type=int, default=VQAConfig.max_cycles_per_episode)
    ap.add_argument("--deterministic", action="store_true",
                    help="insertion-ordered CSM: the same seed reproduces a session exactly")
    ap.add_argument("--no-regions", action="store_true", help="start with the zoom/look targets overlay hidden")
    ap.add_argument("--auto", type=float, default=None, help="advance automatically every N seconds")
    ap.add_argument("--save-frames", default=None, help="also write a PNG per cycle into this directory")
    ap.add_argument("--no-show", action="store_true", help="no window: write every cycle to --save-frames")
    args = ap.parse_args(argv)
    if args.no_show and not args.save_frames:
        ap.error("--no-show needs --save-frames")
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    cfg = VQAConfig(seed=args.seed, refractory_cycles=args.refractory,
                    deliberation_level=args.deliberation, support_gain=args.gain,
                    max_cycles_per_episode=args.max_cycles, deterministic=args.deterministic)
    session = DebugSession.trained(train=args.train, episodes=args.episodes, seed=args.seed,
                                   embedder=args.embedder, acuity=args.toy_acuity, learn=args.learn, config=cfg)
    viewer = Viewer(session, show_regions=not args.no_regions, save_dir=args.save_frames)
    if args.no_show:
        n = 0
        while viewer.advance():
            n += 1
        print(f"wrote {n} frames to {args.save_frames}")
    else:
        viewer.run(auto=args.auto)


if __name__ == "__main__":
    main()
