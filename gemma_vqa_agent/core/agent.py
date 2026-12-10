"""LIDA agent for VQA with active perception.

The answer is not computed by any dedicated module. It is **built in the CSM by
internal actions** that procedural memory selects, and it is
**reported once it becomes conscious**.

Cognitive cycle (one per environment step):

1. **Perception:** sensory-memory detectors add question/hypothesis nodes and a
   periphery node (once per episode) and a fixation node (whenever the eye
   moves) to the CSM. In parallel, the dorsal stream holds this cycle's saccade
   targets: *look* regions previewed from the periphery and *zoom* sub-windows
   previewed from the fovea (:mod:`gemma_vqa_agent.core.perception`).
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
   ``support`` internal action and ``report`` (:mod:`gemma_vqa_agent.core.actions`).
4. **Action:** the behavior's action is found. An internal action runs on the
   CSM, and no motor command is sent that cycle. A motor plan's behavior goes to
   the sensory motor system (:meth:`lidapy.sms.SensoryMotorSystem.run`), which
   emits ``{"eye": box}`` or ``{"answer": ...}`` to the environment.

Procedural memory is fixed: it holds the innate schemes and does not learn or decay.

Usage, from the repository root::

    python -m gemma_vqa_agent.core.agent --embedder toy --test 30
    python -m gemma_vqa_agent.core.agent --embedder ollama --test 10
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

from lidapy.acs import AttentionCodelet
from lidapy.agent import cognitive_cycle
from lidapy.global_workspace import GlobalWorkspace
from lidapy.sbcs import StructureBuildingCodelet
from lidapy.csm import CurrentSituationalModel
from lidapy.internal_actions import is_internal
from lidapy.ps import ActionSelection, ProceduralMemory, ProceduralSystem
from lidapy.sms import SensoryMotorSystem
from lidapy.sensors import Sensor
from lidapy.ss import SensoryMemory, SensorySystem
from lidapy.utils import link_nodes
from lidapy.utils import get_logger

from gemma_vqa_agent.core.actions import _of, build_actions, latest_fixation, strongest_answer
from gemma_vqa_agent.core.embedders import Embedder, make_embedder
from gemma_vqa_agent.core.environment import VQAEnvironment
from gemma_vqa_agent.core.nodes import FixationNode, HypothesisNode, PeripheryNode, QuestionNode
from gemma_vqa_agent.core.perception import DEFAULT_HYPOTHESIS_TEMPLATE, ActivePerception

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
        spread_rate: Rate of the CSM's bounded spreading activation (see
            :meth:`~lidapy.csm.CurrentSituationalModel.run_activation_pass`).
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
    spread_rate: float = 0.3
    seed: int = 0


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
            and action selection). Its schemes are the innate ones and never change.
        trace: One dict per cycle: ``episode``, ``bounds`` (the fovea's), ``action``,
            ``answer_support`` (strongest AnswerNode as ``(answer, activation)``),
            ``commands``.
    """

    def __init__(self, embedder: Embedder, config: VQAConfig | None = None):
        self.embedder = embedder
        self.config = cfg = config or VQAConfig()
        self.logger = get_logger(self.__class__.__name__)

        self.perception = p = ActivePerception(embedder, cfg.hypothesis_template, cfg.grid, cfg.min_box)
        # The question sensor runs first: the eyes' target previews are scored against the question.
        self.sensory_system = SensorySystem(pam=None, sensory_memory=SensoryMemory(sensors=[
            Sensor("question", ventral=[p.detect_question]),
            Sensor("hypothesis", ventral=[p.detect_hypotheses]),
            Sensor("eye_periphery", ventral=[p.detect_periphery], dorsal=[p.detect_look_targets]),
            Sensor("eye_fovea", ventral=[p.detect_fovea], dorsal=[p.detect_zoom_targets]),
        ]))

        def build_fn(nodes):
            for node1, node2 in itertools.combinations(nodes, 2):
                if node1 is not node2 and node1.similarity(node2) > 0.7:
                    link_nodes(node1, node2)
        self.sbcs = [StructureBuildingCodelet(focus_function=lambda csm: csm.get_all_nodes(), build_function=build_fn)]

        self.csm = CurrentSituationalModel(sbcs=self.sbcs, spread_rate=cfg.spread_rate)

        self.conscious = ConsciousContents()

        codelets = [AttentionCodelet(focus, cfg.refractory_cycles, cfg.deliberation_level, name)
                    for name, focus in [("scene", self._scene_focus), ("fixation", self._fixation_focus),
                                        ("integration", self._integration_focus), ("hypothesis", self._hypothesis_focus)]]
        codelets.append(AttentionCodelet(self._answer_focus, cfg.refractory_cycles, 1.0, "answer"))

        # Procedural memory is fixed: no learning, and no decay (with nothing reinforcing
        # schemes, decay would only delete them).
        temperature = cfg.temperature if cfg.temperature is not None else embedder.default_temperature
        actions = build_actions(embedder, p, self.conscious.fixations, temperature, cfg.support_gain)
        self.procedural_system = ProceduralSystem(
            ProceduralMemory(schemes=actions, learning=False, decaying=False),
            ActionSelection(), learning=False)

        # The sensory motor system receives the broadcast and hands it, with the dorsal update, to motor plans.
        self.sensory_motor_system = SensoryMotorSystem(
            actuators=[{"name": "eye"}, {"name": "answer"}],
            motor_plans=[s.action for s in actions if not is_internal(s.action)])

        # The broadcast goes to the conscious contents, the procedural system (which selects a
        # behavior for it) and the sensory motor system (which hands it to motor plans).
        self.gw = GlobalWorkspace(attention_codelets=codelets,
                                  broadcast_receivers=[self.conscious, self.procedural_system,
                                                       self.sensory_motor_system])

        self.executed_action = None  # set by lidapy's cognitive_cycle each cycle
        self.episode = None
        self._cycles = 0
        self._timed_out = False
        self.trace: list[dict] = []

    # -- attention codelet focus functions ---------------------------------------------
    @staticmethod
    def _scene_focus(csm):
        """Scene concern: the task question and the periphery."""
        return [[n for n in csm.get_all_nodes()
                 if isinstance(n, (QuestionNode, PeripheryNode))]]

    @staticmethod
    def _hypothesis_focus(csm):
        """Hypothesis concern: the candidate answers against the newest fixation."""
        nodes = csm.get_all_nodes()
        fixation = latest_fixation(nodes)
        if fixation is None:
            return []
        # TODO: split into multipile coalitions
        return [[n, fixation] for n in nodes if isinstance(n, HypothesisNode)]

    @staticmethod
    def _fixation_focus(csm):
        """Fixation concern: question and the newest fixation."""
        nodes = csm.get_all_nodes()
        # TODO: if Conscious Contents is implemented as a queue,
        #  then latest_fixation() can be replaced with a more intuitive method.
        # conscious contents queue is a part of CSM.
        fixation = latest_fixation(nodes)
        if fixation is None:
            return []
        return [[n for n in nodes if isinstance(n, QuestionNode)] + [fixation]]

    def _integration_focus(self, csm):
        """Integration concern: question and the fixations already conscious this episode (still in the CSM)."""
        nodes = csm.get_all_nodes()
        fixation = latest_fixation(nodes)
        if not fixation:
            return []
        return [[n for n in nodes if isinstance(n, QuestionNode)] + [fixation] + [hyp] for hyp in _of(nodes, HypothesisNode)]

    @staticmethod
    def _answer_focus(csm):
        """The strongest answer structure, if any."""
        best = strongest_answer(csm.get_all_nodes())
        return [[best]] if best else []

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
        """Run one cognitive cycle (:func:`lidapy.agent.cognitive_cycle`) within the current episode.

        Around the cycle the agent handles what is specific to the VQA task: a new
        episode clears the episode's state, and after ``max_cycles_per_episode``
        cycles the strongest answer is reported.

        Returns:
            Motor commands for the environment, or ``None`` (internal action,
            environment done, or nothing conscious).
        """
        if stimuli.get("done"):
            return None
        if stimuli["episode"] != self.episode:
            self._start_episode(stimuli["episode"])

        commands = cognitive_cycle(stimuli, self)
        self._cycles += 1
        if self._cycles >= self.config.max_cycles_per_episode and not (commands and commands.get("answer")):
            nodes = self.csm.get_all_nodes()
            best = strongest_answer(nodes)
            fallback = next(n.answer for n in nodes if isinstance(n, HypothesisNode))
            commands = {"answer": best.answer if best else fallback}
            self._timed_out = True

        best = strongest_answer(self.csm.get_all_nodes())
        self.trace.append({"episode": self.episode, "bounds": stimuli["bounds"],
                           "action": getattr(self.executed_action, "name", None),
                           "answer_support": (best.answer, round(best.activation, 3)) if best else None,
                           "commands": commands})
        return commands

    def run(self, env: VQAEnvironment):
        """Answer every question in ``env``.

        Args:
            env: The environment.

        Returns:
            ``env.results``.
        """
        self.episode = None
        commands = None
        for _ in range(self.config.max_cycles_per_episode * len(env.samples) + 1):
            stimuli = env.execute(motor_commands=commands)
            commands = self.step(stimuli)
            if stimuli.get("done"):
                break
        return env.results
