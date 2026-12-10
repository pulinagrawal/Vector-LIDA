"""The VQA agent's action repertoire: zoom and look saccades, ``support`` internal actions, ``report``.

Every action is **cue-directed and content-agnostic**. Procedural memory chooses
*which operation, with which cue*; similarity in EmbeddingGemma 2 space then
decides *where* the eye lands or *which hypothesis* gets support. Nothing here
picks the answer directly.

==================  ===============  ========================  ======================================
action              kind             scheme expects            effect
==================  ===============  ========================  ======================================
zoom:question       motor plan       QuestionNode              fixate the sub-window of the current
                                                               fovea most similar to the question
zoom:hypotheses     motor plan       HypothesisNode            same, best match to any hypothesis
look:question       motor plan       QuestionNode              fixate the region of the periphery
                                                               most similar to the question (lands
                                                               at half-image scale)
look:hypotheses     motor plan       HypothesisNode            same, best match to any hypothesis
support:fixation    internal action  QuestionNode,             strengthen the AnswerNode of the
                                     FixationNode              hypothesis most similar to the
                                                               newest conscious fixation aligned
                                                               with the conscious question
report              motor plan       AnswerNode                ``{"answer": ...}`` for the AnswerNode
                                                               in the conscious broadcast
==================  ===============  ========================  ======================================

"Scheme expects" is the innate scheme's context: empty nodes (e.g.
``FixationNode()``) of the node types the action is about. An empty node has
no similarity to anything, so it matches only through
:attr:`lidapy.ps.Scheme.type_match`: a small amount (0.01) when the conscious
broadcast holds a node of its type. The cue of a
saccade *is* its expected type: the eye goes to the target that best matches
the broadcast nodes of that type.

``support`` builds the answer as a CSM structure by passing activation from a
conscious cue to a hypothesis. For cue node ``c`` (activation ``a_c``) and
hypotheses ``h_1..h_K``, the cue is first aligned with the conscious question
node(s) ``q``::

    c'  = normalize(c + q)
    p   = softmax(cos(c', h_k) / temperature)
    inc = a_c * gain * (p_best - 1/K) * K / (K - 1)   # 0 for a flat match

The ``AnswerNode`` of the best hypothesis gains ``inc``, up to a cap of 1.0. It is
created on first support. Because ``inc`` scales with the cue's activation, a
percept that has faded in the CSM gives little support, and the answer itself
fades unless fresh evidence keeps arriving. The answer becomes conscious only
when its coalition wins the Global Workspace; ``report`` then sends it.

Cues come **only from the conscious broadcast**, never directly from the CSM. This holds for
saccades too: the Global Workspace delivers the broadcast to the sensory motor
system (:class:`lidapy.sms.SensoryMotorSystem`), which passes it to the motor
plan alongside the dorsal update. The plan uses the broadcast to filter the
dorsal targets.

Zoom and look targets are not chosen from any memory of the episode. They come
from the **dorsal update**, this cycle's sensory targets
(the eye sensor's dorsal detectors, stored in the sensory system's ``dorsal_update``): zoom
targets are previews from the high-resolution fovea, look targets previews from
the low-resolution periphery. Nothing prevents revisiting a place.

To add an action, write a policy (motor) or operation (internal) and append its
innate scheme, ``SchemeUnit(context=[NodeType(), ...], action=...)``, to the list
returned by :func:`build_actions`.
"""
from __future__ import annotations

import numpy as np

from lidapy.utils import Node, link_nodes
from lidapy.actuators import MotorPlan
from lidapy.internal_actions import InternalAction
from lidapy.ps import SchemeUnit

from gemma_vqa_agent.core.embedders import l2_normalize
from gemma_vqa_agent.core.nodes import (AnswerNode, FixationNode, HypothesisNode, PeripheryNode,
                                   QuestionNode, RegionNode)


def _of(nodes, cls):
    return [n for n in nodes if isinstance(n, cls)]

def latest_fixation(nodes) -> FixationNode | None:
    """The most recent fixation among ``nodes``: the most active one.

    A fixation node enters the CSM at activation 1.0 and decays every cycle, so
    the newest fixation is always the most active. No timestamp is needed.
    """
    fixations = _of(nodes, FixationNode)
    return max(fixations, key=lambda f: f.activation) if fixations else None


def strongest_answer(nodes) -> AnswerNode | None:
    """The AnswerNode with the highest activation among ``nodes``."""
    answers = _of(nodes, AnswerNode)
    return max(answers, key=lambda a: a.activation) if answers else None


# -- eye movements (external, parameterised by the dorsal stream) ----------------------

def saccade_plan(name: str, cue_type: type, source: str) -> MotorPlan:
    """An eye movement to the dorsal-stream target, from ``source``, that best matches the cue.

    The sensory motor system hands the plan two separate inputs: the **dorsal
    update** (this cycle's candidate targets, which never enter the CSM) and the
    **conscious broadcast** (the cues). The broadcast filters the targets: of the
    dorsal targets from ``source``, the eye goes to the one most similar to any
    broadcast node of ``cue_type``.

    Args:
        name: Motor plan name.
        cue_type: Node type of the cue (e.g. ``QuestionNode``); the cues are the
            broadcast nodes of this type.
        source: ``"fovea"`` (zoom into the current view) or ``"periphery"`` (look elsewhere).

    Returns:
        A :class:`MotorPlan` that emits ``{"eye": box}``, or
        ``{"eye": None}`` (no-op) if the broadcast has no cue or the dorsal update
        has no target (e.g. zoomed in as far as allowed).
    """
    def policy(dorsal_update, broadcast):
        cues = [c for c in _of(broadcast, cue_type)]
        targets = [r for r in _of(dorsal_update, RegionNode) if r.source == source]
        best = select_target(targets, cues)
        return {"eye": None if best is None else best.box}
    policy.__name__ = name
    return MotorPlan(name, policy)


def select_target(targets: list[Node], cues: list[Node]):
    """The target whose features best match any cue (``None`` if either list is empty)."""
    if not cues or not targets:
        return None
    return max(targets, key=lambda t: max(t.similarity(c) for c in cues))


# -- support (internal: builds the answer structure in the CSM) ----------------------

def support_match(cue: Node, questions: list[Node], hyps: list[Node], temperature: float, gain: float):
    """The arithmetic of ``support``: align the cue with the questions, then match it to the hypotheses.

    Shared by :func:`support_action` and the viewers, so what they display is what the agent does.

    Args:
        cue: The cue node (its features and activation are used).
        questions: QuestionNodes to align the cue with; the cue alone if empty.
        hyps: At least two hypothesis nodes.
        temperature: Softmax temperature over hypothesis similarities.
        gain: Maximum activation added by one fully confident support.

    Returns:
        ``(sims, p, k, inc)``: cosine of the aligned cue to each hypothesis, their
        softmax, the index of the best hypothesis, and the activation it gains.
    """
    c = cue.features
    if questions:
        c = l2_normalize(np.sum([c, *(q.features for q in questions)], axis=0))
    sims = np.array([float(c @ h.features) for h in hyps])
    p = np.exp((sims - sims.max()) / temperature)
    p /= p.sum()
    k, K = int(p.argmax()), len(hyps)
    inc = cue.activation * gain * (p[k] - 1 / K) * K / (K - 1)
    return sims, p, k, inc


def support_action(name: str, temperature: float, gain: float) -> InternalAction:
    """An internal action that strengthens the AnswerNode best matching the newest conscious fixation.

    Args:
        name: Action name.
        temperature: Softmax temperature over hypothesis similarities.
        gain: Maximum activation added by one fully confident support.
    """
    def operation(csm, broadcast_nodes):
        cue_node = latest_fixation(broadcast_nodes)
        hyps = _of(csm.get_all_nodes(), HypothesisNode)
        if cue_node is None or len(hyps) < 2:
            return []
        # Align the cue with the conscious question: the hypothesis that gets support is the
        # one most similar to the question+cue composite, not to the cue alone.
        questions = _of(broadcast_nodes, QuestionNode)
        _, _, k, inc = support_match(cue_node, questions, hyps, temperature, gain)
        best = hyps[k]
        node = next((a for a in _of(csm.get_all_nodes(), AnswerNode) if a.answer == best.answer), None)
        if node is None:
            node = AnswerNode(f"answer:{best.answer}", 0.0, features=best.features, answer=best.answer)
            link_nodes(node, best)
            created = [node]
        else:
            created = []
        node.activation = min(1.0, node.activation + inc)
        for linked in (cue_node, *questions):
            link_nodes(node, linked)
        return created
    return InternalAction(name, operation)


def build_actions(temperature: float, gain: float) -> list[SchemeUnit]:
    """Create the innate schemes, one per action (``report`` included).

    Args:
        temperature: Softmax temperature used by ``support``.
        gain: Maximum activation added by one ``support``.

    Returns:
        One :class:`SchemeUnit` per action, whose context holds empty nodes of the
        types the action expects in the broadcast. ``report`` is the last one.
    """
    def report_policy(dorsal_update, broadcast):
        answer = strongest_answer(broadcast)
        return {"answer": None if answer is None else answer.answer}
    report_policy.__name__ = "report"

    # Each innate scheme: SchemeUnit(context=[empty nodes of the types it expects in the broadcast], action=...).
    # A saccade's cue type is also what it expects.
    actions = [
        SchemeUnit(context=[QuestionNode(), FixationNode()], action=saccade_plan("zoom:question", QuestionNode, "fovea")),
        SchemeUnit(context=[HypothesisNode(), FixationNode()], action=saccade_plan("zoom:hypotheses", HypothesisNode, "fovea")),
        SchemeUnit(context=[QuestionNode(), PeripheryNode()], action=saccade_plan("look:question", QuestionNode, "periphery")),
        SchemeUnit(context=[QuestionNode(), HypothesisNode()], action=saccade_plan("look:hypotheses", HypothesisNode, "periphery")),
        SchemeUnit(context=[QuestionNode(), FixationNode(), HypothesisNode()],
                   action=support_action("support:fixation", temperature, gain)),
        SchemeUnit(context=[AnswerNode()], action=MotorPlan("report", report_policy)),
    ]
    return actions
