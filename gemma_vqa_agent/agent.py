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
   then decay each cycle (the default :class:`lidapy.utils.Decayable` decay). An answer becomes conscious when its
   support beats the perceptual coalitions. That is the agent's
   "confidence", and it is reached more easily as the percepts fade.
3. **Procedural system** (:class:`lidapy.ps.ProceduralSystem`): procedural
   memory finds the scheme that best matches the broadcast, it is instantiated
   as a :class:`~lidapy.ps.Behavior`, and action selection selects a behavior.
   The schemes are cue-directed eye movements (``zoom``, ``look``), a
   ``support`` internal action and ``report`` (:mod:`gemma_vqa_agent.actions`).
4. **Action:** the behavior's action is found. An internal action runs on the
   CSM, and no motor command is sent that cycle. A motor plan's behavior goes to
   the sensory motor system (:meth:`lidapy.sms.SensoryMotorSystem.run`), which
   emits ``{"eye": box}`` or ``{"answer": ...}`` to the environment.
5. **Learning:** lidapy's built-in procedural learning (in
   :mod:`lidapy.ps`) runs every cycle while learning is on.

Usage, from the repository root::

    python -m gemma_vqa_agent.agent --embedder toy --train 60 --test 30
    python -m gemma_vqa_agent.agent --embedder ollama --train 20 --test 10
    python -m gemma_vqa_agent.agent --train 0 --test 30           # untrained baseline
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import itertools
import argparse
from dataclasses import dataclass

from lidapy.acs import AttentionCodelet
from lidapy.global_workspace import GlobalWorkspace
from lidapy.sbcs import StructureBuildingCodelet
from lidapy.csm import CurrentSituationalModel
from lidapy.internal_actions import is_internal
from lidapy.ps import ActionSelection, ProceduralMemory, ProceduralSystem
from lidapy.sms import SensoryMotorSystem
from lidapy.ss import SensoryMemory, SensorySystem
from lidapy.utils import link_nodes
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
        support_gain: Maximum activation one ``support`` action adds.
        temperature: Softmax temperature inside ``support``. ``None`` uses the
            embedder's default.
        grid: Look / zoom boxes per axis (overlapping, half the parent's size).
        min_box: Smallest zoom box (fraction of the image width). 0.12 lets zoom
            go from the 1/2-size look boxes down to 1/4 and then 1/8 of the image.
        hypothesis_template: Format string with ``{question}`` and ``{choice}``.
        max_cycles_per_episode: After this many cycles the strongest AnswerNode is
            reported (or the first choice, if there is none).
        deterministic: Keep CSM nodes in insertion order (:class:`OrderedCSM`), so
            ties (e.g. between equally good saccade targets) break the same way
            on every run and a seed reproduces a run exactly. ``False`` uses the
            stock CSM, whose ``set`` iterates in memory-address order and so varies
            between runs.
        spread_rate: Rate of the CSM's bounded spreading activation (see
            :meth:`~lidapy.csm.CurrentSituationalModel.run_activation_pass`).
        normalize_spread: Spread a weighted mean of neighbour activations instead of
            their sum, so clusters of near-duplicate nodes don't saturate at 1.
        seed: Seed for the synthetic scenes.
    """
    deliberation_level: float = 0.6
    refractory_cycles: int = 2
    support_gain: float = 0.35
    temperature: float | None = None
    grid: int = 3
    min_box: float = 0.12
    hypothesis_template: str = DEFAULT_HYPOTHESIS_TEMPLATE
    max_cycles_per_episode: int = 12
    deterministic: bool = False
    spread_rate: float = 0.3
    normalize_spread: bool = False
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
    """A LIDA agent that looks at an image and builds an answer in its CSM.

    Args:
        embedder: Joint text/image embedder (EmbeddingGemma 2 or the toy).
        config: Hyper-parameters; defaults to ``VQAConfig()``.

    Attributes:
        procedural_system: The :class:`~lidapy.ps.ProceduralSystem` (procedural memory
            and action selection). Its schemes persist across episodes and :meth:`run` calls.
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

        def build_fn(nodes):
            for node1, node2 in itertools.combinations(nodes, 2):
                if node1 is not node2 and node1.similarity(node2) > 0.7:
                    link_nodes(node1, node2)
        self.sbcs = [StructureBuildingCodelet(focus_function=lambda csm: csm.get_all_nodes(), build_function=build_fn)]
        csm_cls = OrderedCSM if cfg.deterministic else CurrentSituationalModel
        self.csm = csm_cls(sbcs=self.sbcs, spread_rate=cfg.spread_rate, normalize_spread=cfg.normalize_spread)

        self.conscious = ConsciousContents()
        temperature = cfg.temperature if cfg.temperature is not None else embedder.default_temperature
        actions = build_actions(embedder, p, self.conscious.fixations, temperature, cfg.support_gain)
        # The sensory motor system receives the broadcast and hands it, with the dorsal update, to motor plans.
        self.sensory_motor_system = SensoryMotorSystem(
            actuators=[{"name": "eye"}, {"name": "answer"}],
            motor_plans=[s.action for s in actions if not is_internal(s.action)])
        codelets = [AttentionCodelet(focus, cfg.refractory_cycles, cfg.deliberation_level, name)
                    for name, focus in [("scene", self._scene_focus), ("fixation", self._fixation_focus),
                                        ("integration", self._integration_focus), ("hypothesis", self._hypothesis_focus)]]
        codelets.append(AttentionCodelet(self._answer_focus, cfg.refractory_cycles, 1.0, "answer"))
        self.gw = GlobalWorkspace(attention_codelets=codelets,
                                  broadcast_receivers=[self.conscious, self.sensory_motor_system])

        self.procedural_system = ProceduralSystem(ProceduralMemory(schemes=actions), ActionSelection())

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
        """Clear episode state; procedural memory persists."""
        self.episode, self._cycles, self._timed_out = episode, 0, False
        self.perception.reset()
        self.csm.nodes.clear()
        self.gw.reset()
        self.conscious.nodes.clear()
        # Behaviors are instantiated for this episode's broadcasts; last episode's must not be selected.
        self.procedural_system.acs.behaviors.clear()
        self.procedural_system.acs.active_behavior = None

    def step(self, stimuli):
        """Run one cognitive cycle.

        Returns:
            Motor commands for the environment, or ``None`` (internal action,
            environment done, or nothing conscious).
        """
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
            behavior = self.procedural_system.run(coalition)
            action = behavior.find_action(coalition) if behavior is not None else None
            if is_internal(action):
                action.execute(self.csm, broadcast)
            elif action is not None:
                # The SMS already holds the broadcast (it is a GW broadcast receiver); it gives the plan
                # the dorsal update (this cycle's saccade targets, straight from perception) and the
                # broadcast, whose nodes are the cues that filter those targets.
                self.sensory_motor_system.run(selected_behavior=behavior,
                                              dorsal_update=self.perception.dorsal_update(),
                                              winning_coalition=coalition)
                commands = self.sensory_motor_system.get_motor_commands()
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
            learn: ``True`` runs lidapy's built-in procedural learning. ``False``
                evaluates with procedural memory frozen.

        Returns:
            ``env.results``.
        """
        self.procedural_system.pm.learn = learn
        self.procedural_system.is_learning = learn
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
    ap = argparse.ArgumentParser(description="LIDA VQA agent with active perception",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--train", type=int, default=60, help="training episodes (0 = untrained)")
    ap.add_argument("--test", type=int, default=30, help="held-out evaluation episodes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embedder", default="toy", choices=["ollama", "toy"])
    ap.add_argument("--ollama-model", default="embeddinggemma-2:740m")
    ap.add_argument("--toy-acuity", type=float, default=0.02,
                    help="toy embedder: min fraction of the view a blob must cover to be seen")
    ap.add_argument("--deterministic", action="store_true",
                    help="insertion-ordered CSM: the same seed reproduces a run exactly")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.embedder == "ollama":
        embedder = make_embedder("ollama", model=args.ollama_model)
    else:
        embedder = make_embedder("toy", min_blob_fraction=args.toy_acuity)
    agent = VQALidaAgent(embedder, VQAConfig(seed=args.seed, deterministic=args.deterministic))
    if args.train:
        train_env = VQAEnvironment(synthetic_samples(args.train, seed=args.seed))
        agent.run(train_env, learn=True)
        print(f"[train] episodes={args.train} accuracy={train_env.accuracy():.3f}")
    print(f"[memory] schemes={len(agent.procedural_system.pm.schemes)}")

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
