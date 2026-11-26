"""LIDA agent for VQA with active perception and learned procedural behaviour.

The answer is not computed by any dedicated module. It is **built in the CSM by
internal actions** that procedural memory learns to select, and it is
**reported once it becomes conscious**.

Cognitive cycle (one per environment step):

1. **Perception:** sensory-memory detectors add question/hypothesis nodes and a
   periphery node (once per episode) and a fixation node (whenever the eye
   moves) to the CSM. In parallel, the dorsal stream holds this cycle's saccade
   targets: *look* regions previewed from the periphery and *zoom* sub-windows
   previewed from the fovea (:mod:`gemma_vqa_agent.perception`).
2. **Global Workspace** (:class:`lidapy.global_workspace.GlobalWorkspace`):
   five attention codelets, one per concern, compete:

   * *scene*: [question, periphery];
   * *fixation*: [question, newest fixation];
   * *integration*: [question, fixations that have been conscious this episode];
   * *hypothesis*: [hypotheses, newest fixation] (the candidates against what is seen);
   * *answer*: [strongest ``AnswerNode``].

   A coalition's activation is the mean activation of its nodes times its
   codelet's activation (``deliberation_level`` for the perceptual codelets,
   1 for the answer codelet). The winner is broadcast, and **its codelet is
   refractory** for ``refractory_cycles`` cycles (LIDA's attentional blink), so
   concerns take turns in consciousness. Percepts enter the CSM at onset
   (question/periphery at episode start, a fixation node each time the eye moves) and
   then decay at ``csm_decay`` per cycle. An answer becomes conscious when its
   support beats the perceptual coalitions. That is the agent's
   "confidence", and it is reached more easily as the percepts fade.
3. **Procedural memory**
   (:class:`lidapy.procedural_learning.LearningProceduralMemory`) selects an
   action for the broadcast:

   * an answer in the broadcast triggers the innate ``report`` reflex;
   * otherwise, among the actions whose expected node types are in the
     broadcast, a learned, context-specific scheme or stream (or an innate
     default) picks a cue-directed eye movement (``zoom`` or ``look``) or a ``support`` internal action
     (:mod:`gemma_vqa_agent.actions`).
4. **Action:** internal actions run on the CSM, and no motor command is sent
   that cycle. Motor plans emit ``{"eye": box}`` or ``{"answer": ...}`` to the
   environment.
5. **Learning:** when the environment reports correctness, procedural memory
   receives reward +1/-1 for the episode. It creates and reinforces
   context-specific schemes, and chunks rewarded sequences into behaviour
   streams.

Usage, from the repository root::

    python -m gemma_vqa_agent.agent --embedder toy --train 60 --test 30
    python -m gemma_vqa_agent.agent --embedder gemma --train 20 --test 10
    python -m gemma_vqa_agent.agent --train 0 --test 30           # untrained baseline
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lidapy.acs import AttentionCodelet
from lidapy.global_workspace import GlobalWorkspace
from lidapy.csm import CurrentSituationalModel
from lidapy.internal_actions import is_internal
from lidapy.procedural_learning import LearningProceduralMemory
from lidapy.sms import SensoryMotorSystem
from lidapy.ss import SensoryMemory, SensorySystem
from lidapy.utils import get_logger

from gemma_vqa_agent.actions import build_actions, latest_fixation, strongest_answer
from gemma_vqa_agent.embedders import Embedder, make_embedder
from gemma_vqa_agent.environment import VQAEnvironment, synthetic_samples
from gemma_vqa_agent.nodes import FixationNode, HypothesisNode, PeripheryNode, QuestionNode
from gemma_vqa_agent.perception import DEFAULT_HYPOTHESIS_TEMPLATE, ActivePerception

logger = get_logger(__name__)


@dataclass
class VQAConfig:
    """Hyper-parameters of :class:`VQALidaAgent`.

    Attributes:
        deliberation_level: Activation of the perceptual attention codelets. An
            AnswerNode must out-compete their coalitions to become conscious.
        refractory_cycles: Cycles an attention codelet stays refractory after its
            coalition wins. Keep it below the number of perceptual codelets (4), so
            some perceptual coalition always competes.
        csm_decay: Per-cycle activation decay of CSM content (1 = no decay).
        support_gain: Maximum activation one ``support`` action adds.
        temperature: Softmax temperature inside ``support``. ``None`` uses the
            embedder's default.
        grid: Look / zoom boxes per axis (overlapping, half the parent's size).
        min_box: Smallest zoom box (fraction of the image width). 0.12 lets zoom
            go from the 1/2-size look boxes down to 1/4 and then 1/8 of the image.
        hypothesis_template: Format string with ``{question}`` and ``{choice}``.
        max_cycles_per_episode: After this many cycles the strongest AnswerNode is
            reported (or the first choice, if there is none). A timed-out episode
            is rewarded -1 whatever the outcome, so "never commit" isn't learned.
        epsilon: Exploration probability during training.
        learning_rate: Selectionist learning rate ``α``.
        discount: Reward discount ``γ`` per step back in time.
        merge_threshold: Context similarity needed for experience to merge into
            (and to override) an existing scheme. Lower values generalise more.
        stream_threshold: Context similarity needed for a running stream to continue.
        deterministic: Keep CSM nodes in insertion order (:class:`OrderedCSM`), so
            ties (e.g. between equally good saccade targets) break the same way
            on every run and a seed reproduces a run exactly. ``False`` uses the
            stock CSM, whose ``set`` iterates in memory-address order and so varies
            between runs.
        innate_activation: Base activation of the innate schemes; their score is
            ``context_match × innate_activation`` (at most 0.01 × this), the bar a
            learned scheme must beat.
        seed: Seed for exploration and tie-breaking.
    """
    deliberation_level: float = 0.6
    refractory_cycles: int = 2
    csm_decay: float = 0.85
    support_gain: float = 0.35
    temperature: float | None = None
    grid: int = 3
    min_box: float = 0.12
    hypothesis_template: str = DEFAULT_HYPOTHESIS_TEMPLATE
    max_cycles_per_episode: int = 12
    epsilon: float = 0.1
    learning_rate: float = 0.3
    discount: float = 0.9
    merge_threshold: float = 0.85
    stream_threshold: float = 0.85
    innate_activation: float = 0.25
    deterministic: bool = False
    seed: int = 0


class OrderedNodeSet:
    """A set of nodes that iterates in insertion order (a ``set`` replacement for the CSM)."""

    def __init__(self):
        self._items: dict = {}

    def add(self, node):
        self._items[node] = None

    def remove(self, node):
        del self._items[node]

    def discard(self, node):
        self._items.pop(node, None)

    def clear(self):
        self._items.clear()

    def __contains__(self, node):
        return node in self._items

    def __iter__(self):
        return iter(list(self._items))

    def __len__(self):
        return len(self._items)


class OrderedCSM(CurrentSituationalModel):
    """A :class:`~lidapy.csm.CurrentSituationalModel` whose nodes keep insertion order, for reproducible runs."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.nodes = OrderedNodeSet()
        self._decayable_items = self.nodes  # decay must act on the same container


# TODO: this is a typical structure in LIDA called conscious contents queue. It is implemented as a queue data structure. 
class ConsciousContents:
    """Global Workspace broadcast receiver that remembers this episode's conscious nodes."""

    def __init__(self):
        self.nodes: list = []

    def receive_broadcast(self, coalition):
        """Append the broadcast coalition's nodes."""
        self.nodes.extend(coalition.get_nodes())

    def fixations(self) -> list[FixationNode]:
        """Distinct conscious fixations, in order of first broadcast."""
        seen, out = set(), []
        for n in self.nodes:
            if isinstance(n, FixationNode) and id(n) not in seen:
                seen.add(id(n))
                out.append(n)
        return out


class VQALidaAgent:
    """A LIDA agent that learns how to look and how to build an answer.

    Args:
        embedder: Joint text/image embedder (EmbeddingGemma 2 or the toy).
        config: Hyper-parameters; defaults to ``VQAConfig()``.

    Attributes:
        procedural_memory: The :class:`LearningProceduralMemory`. Its learned
            schemes and streams persist across episodes and across :meth:`run` calls.
        trace: One dict per cycle: ``episode``, ``bounds`` (the fovea's), ``action``,
            ``answer_support`` (strongest AnswerNode as ``(answer, activation)``),
            ``commands``.
    """

    def __init__(self, embedder: Embedder, config: VQAConfig | None = None):
        self.embedder = embedder
        self.config = cfg = config or VQAConfig()
        self.logger = get_logger(self.__class__.__name__)

        self.perception = p = ActivePerception(embedder, cfg.hypothesis_template, cfg.grid, cfg.min_box)
        self.sensory_system = SensorySystem(pam=None, sensory_memory=SensoryMemory(
            sensors=[{"name": "fovea", "modality": "image"}, {"name": "periphery", "modality": "image"},
                     {"name": "question", "modality": "text"}],
            feature_detectors={"question": p.detect_question, "periphery": p.detect_periphery,
                               "fovea": p.detect_fovea}))
        self.csm = OrderedCSM() if cfg.deterministic else CurrentSituationalModel()
        self.csm.decay_rate = cfg.csm_decay

        self.conscious = ConsciousContents()
        temperature = cfg.temperature if cfg.temperature is not None else embedder.default_temperature
        actions, report = build_actions(embedder, p, self.conscious.fixations, temperature, cfg.support_gain)
        # The sensory motor system receives the broadcast and hands it, with the dorsal update, to motor plans.
        self.sensory_motor_system = SensoryMotorSystem(
            actuators=[{"name": "eye"}, {"name": "answer"}],
            motor_plans=[s.action for s in actions if not is_internal(s.action)] + [report.action])
        codelets = [AttentionCodelet(focus, cfg.refractory_cycles, cfg.deliberation_level, name)
                    for name, focus in [("scene", self._scene_focus), ("fixation", self._fixation_focus),
                                        ("integration", self._integration_focus), ("hypothesis", self._hypothesis_focus)]]
        codelets.append(AttentionCodelet(self._answer_focus, cfg.refractory_cycles, 1.0, "answer"))
        self.gw = GlobalWorkspace(attention_codelets=codelets,
                                  broadcast_receivers=[self.conscious, self.sensory_motor_system])
        self.gw.decay_rate = 0.5  # stale coalitions fade fast

        self.procedural_memory = LearningProceduralMemory(
            actions, reflexes=[report], epsilon=cfg.epsilon, learning_rate=cfg.learning_rate,
            discount=cfg.discount, merge_threshold=cfg.merge_threshold,
            stream_threshold=cfg.stream_threshold, innate_activation=cfg.innate_activation, seed=cfg.seed)

        self.episode = None
        self._cycles = 0
        self._timed_out = False
        self.trace: list[dict] = []

    # -- attention codelet focus functions ---------------------------------------------
    @staticmethod
    def _scene_focus(csm):
        """Scene concern: the task question and the periphery."""
        return [n for n in csm.get_all_nodes()
                if isinstance(n, (QuestionNode, PeripheryNode))], None

    @staticmethod
    def _hypothesis_focus(csm):
        """Hypothesis concern: the candidate answers against the newest fixation."""
        nodes = csm.get_all_nodes()
        fixation = latest_fixation(nodes)
        if fixation is None:
            return [], None
        return [n for n in nodes if isinstance(n, HypothesisNode)] + [fixation], None

    @staticmethod
    def _fixation_focus(csm):
        """Fixation concern: question and the newest fixation."""
        nodes = csm.get_all_nodes()
        # TODO: if Conscious Contents is implemented as a queue,
        #  then latest_fixation() can be replaced with a more intuitive method.
        # conscious contents queue is a part of CSM.
        fixation = latest_fixation(nodes)
        if fixation is None:
            return [], None
        return [n for n in nodes if isinstance(n, QuestionNode)] + [fixation], None

    def _integration_focus(self, csm):
        """Integration concern: question and the fixations already conscious this episode (still in the CSM)."""
        nodes = csm.get_all_nodes()
        present = set(map(id, nodes))
        fixations = [g for g in self.conscious.fixations() if id(g) in present]
        if not fixations:
            return [], None
        return [n for n in nodes if isinstance(n, QuestionNode)] + fixations, None

    @staticmethod
    def _answer_focus(csm):
        """The strongest answer structure, if any."""
        best = strongest_answer(csm.get_all_nodes())
        return ([best] if best else []), None

    # -- cognitive cycle ---------------------------------------------------------------
    def _start_episode(self, episode):
        """Clear episode state; learned procedural knowledge persists."""
        self.episode, self._cycles, self._timed_out = episode, 0, False
        self.perception.reset()
        self.csm.nodes.clear()
        self.gw.reset()
        self.conscious.nodes.clear()
        self.sensory_motor_system.reset()
        self.procedural_memory.end_episode()

    def step(self, stimuli):
        """Run one cognitive cycle.

        Returns:
            Motor commands for the environment, or ``None`` (internal action,
            environment done, or nothing conscious).
        """
        feedback = stimuli.get("feedback")
        if feedback and feedback.get("correct") is not None:
            self.procedural_memory.reward(1.0 if feedback["correct"] and not self._timed_out else -1.0)
        if stimuli.get("done"):
            return None
        if stimuli["episode"] != self.episode:
            self._start_episode(stimuli["episode"])

        self.csm.run(self.sensory_system.process(stimuli))
        coalition = self.gw.run(self.csm)
        self._cycles += 1
        commands, action = None, None
        if coalition is not None:
            broadcast = coalition.get_nodes()
            action = self.procedural_memory.select(broadcast)
            if is_internal(action):
                action.execute(self.csm, broadcast)
            elif action is not None:
                # The SMS already holds the broadcast (it is a GW broadcast receiver); it gives the plan
                # the dorsal update (this cycle's saccade targets, straight from perception) and the
                # broadcast, whose nodes are the cues that filter those targets.
                commands = self.sensory_motor_system.execute(action, self.perception.dorsal_update())
        if self._cycles >= self.config.max_cycles_per_episode and not (commands and commands.get("answer")):
            nodes = self.csm.get_all_nodes()
            best = strongest_answer(nodes)
            fallback = next(n.answer for n in nodes if isinstance(n, HypothesisNode))
            commands = {"answer": best.answer if best else fallback}
            self._timed_out = True

        best = strongest_answer(self.csm.get_all_nodes())
        self.trace.append({"episode": self.episode, "bounds": stimuli["bounds"],
                           "action": getattr(action, "name", None),
                           "answer_support": (best.answer, round(best.activation, 3)) if best else None,
                           "commands": commands})
        return commands

    def run(self, env: VQAEnvironment, learn: bool = True):
        """Answer every question in ``env``.

        Args:
            env: The environment.
            learn: ``True`` trains (exploration + learning). ``False`` evaluates
                greedily with procedural memory frozen.

        Returns:
            ``env.results``.
        """
        self.procedural_memory.learning = learn
        self.episode = None
        commands = None
        for _ in range(self.config.max_cycles_per_episode * len(env.samples) + 1):
            stimuli = env.execute(motor_commands=commands)
            commands = self.step(stimuli)
            if stimuli.get("done"):
                break
        return env.results


def main(argv=None):
    """CLI: train on synthetic scenes, then evaluate on held-out ones.

    Returns:
        Held-out accuracy.
    """
    ap = argparse.ArgumentParser(description="LIDA VQA agent with learned active perception",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--train", type=int, default=60, help="training episodes (0 = untrained)")
    ap.add_argument("--test", type=int, default=30, help="held-out evaluation episodes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embedder", default="toy", choices=["gemma", "ollama", "toy"])
    ap.add_argument("--ollama-model", default="embeddinggemma-2:740m")
    ap.add_argument("--truncate-dim", type=int, default=None, choices=[768, 512, 256, 128])
    ap.add_argument("--toy-acuity", type=float, default=0.02,
                    help="toy embedder: min fraction of the view a blob must cover to be seen")
    ap.add_argument("--merge-threshold", type=float, default=VQAConfig.merge_threshold)
    ap.add_argument("--epsilon", type=float, default=VQAConfig.epsilon)
    ap.add_argument("--deterministic", action="store_true",
                    help="insertion-ordered CSM: the same seed reproduces a run exactly")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.embedder == "gemma":
        embedder = make_embedder("gemma", truncate_dim=args.truncate_dim)
    elif args.embedder == "ollama":
        embedder = make_embedder("ollama", model=args.ollama_model)
    else:
        embedder = make_embedder("toy", min_blob_fraction=args.toy_acuity)
    agent = VQALidaAgent(embedder, VQAConfig(merge_threshold=args.merge_threshold, epsilon=args.epsilon,
                                             seed=args.seed, deterministic=args.deterministic))
    if args.train:
        train_env = VQAEnvironment(synthetic_samples(args.train, seed=args.seed))
        agent.run(train_env, learn=True)
        print(f"[train] episodes={args.train} accuracy={train_env.accuracy():.3f}")
    pm = agent.procedural_memory
    print(f"[memory] learned schemes={len(pm.learned)} streams={len(pm.streams)}")

    agent.trace.clear()
    test_env = VQAEnvironment(synthetic_samples(args.test, seed=args.seed + 10_000))
    results = agent.run(test_env, learn=False)
    mean_cycles = len(agent.trace) / max(len(results), 1)
    print(f"[test]  episodes={args.test} accuracy={test_env.accuracy():.3f} mean cycles={mean_cycles:.1f}")
    if args.verbose:
        for r in results:
            acts = [t["action"] for t in agent.trace if t["episode"] == r["index"]]
            mark = "✓" if r["correct"] else "✗"
            print(f"  {mark} {r['question']!r} -> {r['answer']!r} (gt={r['ground_truth']!r}): "
                  f"{' → '.join(map(str, acts))}")
    return test_env.accuracy()


if __name__ == "__main__":
    main()
