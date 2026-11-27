"""Reward-driven procedural learning: context-specific schemes and behaviour streams.

:class:`LearningProceduralMemory` extends :class:`lidapy.ps.ProceduralMemory`
(without modifying ``lidapy/ps.py``). It selects an action for each conscious
broadcast and learns from end-of-episode rewards:

* **Innate schemes:** one :class:`~lidapy.ps.SchemeUnit` per action. Its
  context may hold **empty nodes** (no content, no features), e.g. ``[FixationNode()]``
  for a "support from the fixation" scheme. They say which node types the
  action is about.
* **Applicability:** a scheme is considered (selected, explored, or continued
  in a stream) only if the broadcast shares at least one node type with its
  context. A scheme with an empty context is always applicable and matches at
  a neutral level (:data:`NEUTRAL_MATCH`). Before learning, the agent explores
  every applicable action.
* **Reflexes:** fixed ``(precondition, action)`` rules checked before any
  scheme. They are not learned (e.g. "if an answer is conscious, report it").
* **Context-specific schemes**, created and tuned by :meth:`reward`:

  1. *Instructionist:* every executed step is merged into the learned scheme
     with the same action and the most similar context (similarity ≥
     ``merge_threshold``). If there is none, a new scheme is created with that
     step's context snapshot.
  2. *Selectionist:* the base activation of each such scheme moves towards the
     discounted reward, ``b += α (γ^(T-1-t)·r − b)``. That makes it an estimate
     of how good the action is in that context.
  3. *Chunking:* after a rewarded episode, the executed sequence of
     context-specific schemes becomes a **behaviour stream** (a
     :class:`~lidapy.ps.Scheme` whose ``action_stream`` is those units),
     recruited by the context of its first step.

* **Selection:** for each action, the best-matching learned scheme (if its
  context matches ≥ ``merge_threshold``) replaces the innate default, and
  ``score = context_match(scheme.context, broadcast) ×
  base_activation``. A selected stream runs one unit per cycle, as long as
  each next unit's context still matches the broadcast (≥ ``stream_threshold``);
  otherwise it is abandoned. During learning, ε-greedy exploration picks a
  random innate action.

Context matching (:func:`context_match`) compares each context node only with
broadcast nodes of the same Python type: cosine similarity if both have
``features``, otherwise equality of ``content``. A context node whose type is
present gets at least :data:`TYPE_MATCH` (0.01), so a type-only match (e.g. an
empty node) is small but non-zero; a missing type gets 0.

Innate schemes are given either as plain actions (empty context) or as
``SchemeUnit(context=[NodeType(), ...], action=...)``. Contexts are always
lists of nodes.

Typical loop::

    pm = LearningProceduralMemory(actions=[look_left, look_right,
                                           SchemeUnit(context=[Clue()], action=answer)])
    action = pm.select(coalition.get_nodes())   # once per cognitive cycle
    ...
    pm.reward(+1.0)                              # once per episode; also ends it

The extension points are :meth:`select`, :meth:`credit` and :meth:`chunk`;
override them individually.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from lidapy.ps import ProceduralMemory, Scheme, SchemeUnit
from lidapy.utils import Node, get_logger

logger = get_logger(__name__)

#: Match score of a scheme with an empty context.
NEUTRAL_MATCH = 0.5

#: Minimum match of a context node when the broadcast holds a node of its type.
TYPE_MATCH = 0.01


def node_similarity(a: Node, b: Node) -> float:
    """Cosine similarity of two nodes' ``features`` if both have them, else ``content`` equality."""
    fa, fb = getattr(a, "features", None), getattr(b, "features", None)
    if fa is not None and fb is not None:
        fa, fb = np.asarray(fa, dtype=np.float32), np.asarray(fb, dtype=np.float32)
        denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
        return float(fa @ fb / denom) if denom > 0 else 0.0
    return 1.0 if a.content == b.content else 0.0


def context_match(context: Sequence[Node], nodes: Sequence[Node]) -> float:
    """How well ``nodes`` (e.g. a broadcast) satisfy a scheme ``context``.

    Args:
        context: Context nodes: remembered instances and/or empty nodes (e.g. ``FixationNode()``).
        nodes: The nodes to match against.

    Returns:
        The mean, over context nodes, of the best similarity to a node of the
        same type in ``nodes``, at least :data:`TYPE_MATCH` when such a node
        exists and 0 when none does. :data:`NEUTRAL_MATCH` for an empty context.
    """
    if not context:
        return NEUTRAL_MATCH
    total = 0.0
    for c in context:
        same = [n for n in nodes if type(n) is type(c)]
        if same:
            total += max(TYPE_MATCH, max(node_similarity(c, n) for n in same))
    return total / len(context)


def shares_type(context: Sequence[Node], nodes: Sequence[Node]) -> bool:
    """True if ``context`` is empty or ``nodes`` hold a node of the type of at least one context node."""
    types = {type(n) for n in nodes}
    return not context or any(type(c) in types for c in context)


@dataclass
class Reflex:
    """An innate, unlearned rule: run ``action`` whenever ``precondition(nodes)`` holds."""
    precondition: Callable[[list[Node]], bool]
    action: object
    name: str = "reflex"


@dataclass
class TraceStep:
    """One selection in the current episode.

    Attributes:
        context: Copies of the broadcast nodes the action was selected for.
        action: The selected action (``MotorPlan`` or ``InternalAction``).
        unit: The scheme unit that proposed it (``None`` for reflexes).
        stream: The behaviour stream being executed, if any.
    """
    context: list[Node]
    action: object
    unit: SchemeUnit | None
    stream: Scheme | None


class LearningProceduralMemory(ProceduralMemory):
    """Procedural memory that learns context-specific schemes and streams from reward.

    Args:
        actions: Learnable actions. Each is a plain action (innate scheme with an
            empty context) or a :class:`~lidapy.ps.SchemeUnit` whose context
            holds empty nodes of the types the action expects (e.g. ``[Clue()]``).
        reflexes: Unlearned :class:`Reflex` rules, checked first, in order.
        epsilon: Exploration probability while learning.
        learning_rate: ``α`` of the selectionist update.
        discount: ``γ``; earlier steps of an episode get ``γ^(T-1-t)`` of the reward.
        merge_threshold: Context match needed to merge a step into an existing
            scheme (or an episode into an existing stream) instead of creating one.
        stream_threshold: Context match needed for a running stream to continue.
        innate_activation: Base activation of the innate schemes. Their score,
            the bar learned schemes must beat, is ``context_match × innate_activation``:
            ``TYPE_MATCH × innate_activation`` for a context of empty nodes whose
            types are all present, and ``NEUTRAL_MATCH × innate_activation`` for
            an empty context.
        seed: Seed for exploration and tie-breaking.

    Attributes:
        innate: The innate scheme units, one per action.
        learned: Context-specific scheme units created by :meth:`credit`.
        streams: Behaviour streams created by :meth:`chunk`.
        learning: When False, :meth:`select` is greedy and :meth:`reward` only ends the episode.
        trace: Steps of the current episode.
    """

    def __init__(self, actions: Sequence, reflexes: Sequence[Reflex] = (), epsilon: float = 0.1,
                 learning_rate: float = 0.3, discount: float = 0.9, merge_threshold: float = 0.95,
                 stream_threshold: float = 0.9, innate_activation: float = 0.5,
                 seed: int | None = None):
        innate = [a if isinstance(a, SchemeUnit) else SchemeUnit(action=a) for a in actions]
        for unit in innate:
            unit.base_activation = innate_activation
        super().__init__(schemes=innate, learn=False)
        self.decayables = []  # learned values must not silently decay away
        self.innate = innate
        self._innate_of = {id(u.action): u for u in innate}
        self.learned: list[SchemeUnit] = []
        self.streams: list[Scheme] = []
        self.reflexes = list(reflexes)
        self.epsilon = epsilon
        self.learning_rate = learning_rate
        self.discount = discount
        self.merge_threshold = merge_threshold
        self.stream_threshold = stream_threshold
        self.learning = True
        self.trace: list[TraceStep] = []
        self.active_stream: Scheme | None = None
        self._stream_pos = 0
        self.rng = random.Random(seed)

    # -- selection ---------------------------------------------------------------
    def score(self, scheme: Scheme, nodes: Sequence[Node]) -> float:
        """Selection score of ``scheme`` for the broadcast ``nodes``: context match × base activation."""
        return context_match(scheme.context, nodes) * scheme.base_activation

    def applicable(self, action, nodes: Sequence[Node]) -> bool:
        """True if the broadcast ``nodes`` share at least one node type with ``action``'s innate scheme."""
        innate = self._innate_of.get(id(action))
        return innate is None or shares_type(innate.context, nodes)

    def select(self, nodes: Sequence[Node]):
        """Choose the action for this cycle's broadcast and record it in the trace.

        The order is: reflexes, then continuing the active stream, then
        exploration (while learning), then the best-scoring stream or scheme.
        Ties are broken at random.

        Args:
            nodes: The broadcast (winning coalition) nodes.

        Returns:
            The selected action object, or ``None`` if no action is applicable.
        """
        nodes = list(nodes)
        for reflex in self.reflexes:
            if reflex.precondition(nodes):
                return self._record(nodes, reflex.action, None, None)

        if self.active_stream is not None:
            units = self.active_stream.action_stream
            if self._stream_pos < len(units) and self.applicable(units[self._stream_pos].action, nodes) and \
                    context_match(units[self._stream_pos].context, nodes) >= self.stream_threshold:
                unit = units[self._stream_pos]
                self._stream_pos += 1
                return self._record(nodes, unit.action, unit, self.active_stream)
            self.active_stream = None  # context diverged (or stream finished): fall back

        options = self.candidates(nodes)
        if not options:
            return None
        if self.learning and self.rng.random() < self.epsilon:
            unit = self.rng.choice([u for u in self.innate if self.applicable(u.action, nodes)])
            return self._record(nodes, unit.action, unit, None)

        streams = [s for s in self.streams if self.applicable(s.action_stream[0].action, nodes)]
        scored = [(self.score(s, nodes), s) for s in streams + options]
        best = max(score for score, _ in scored)
        choice = self.rng.choice([s for score, s in scored if score >= best - 1e-9])
        if choice in self.streams:
            self.active_stream, self._stream_pos = choice, 1
            unit = choice.action_stream[0]
            return self._record(nodes, unit.action, unit, choice)
        return self._record(nodes, choice.action, choice, None)

    def candidates(self, nodes: Sequence[Node]) -> list[SchemeUnit]:
        """One scheme unit per applicable action for this context.

        Actions whose innate scheme shares no node type with ``nodes`` are left out,
        and only learned schemes that share a node type are matched.
        For each remaining action, the best-matching learned scheme is used if its context
        matches at least ``merge_threshold``; otherwise the innate default is used.
        So context-specific experience, good or bad, *replaces* the innate default
        in familiar contexts. A punished action is avoided there, not just outranked.
        """
        out = []
        for innate in self.innate:
            if not shares_type(innate.context, nodes):
                continue
            matches = [(context_match(u.context, nodes), u) for u in self.learned
                       if u.action is innate.action and shares_type(u.context, nodes)]
            score, unit = max(matches, key=lambda m: m[0], default=(0.0, None))
            out.append(unit if unit is not None and score >= self.merge_threshold else innate)
        return out

    def _record(self, nodes, action, unit, stream):
        self.trace.append(TraceStep([n.copy() for n in nodes], action, unit, stream))
        return action

    # -- learning ------------------------------------------------------------------
    def reward(self, r: float) -> None:
        """Learn from the episode's outcome, then end the episode.

        Args:
            r: Reward for the whole episode (e.g. +1 correct, -1 wrong).
        """
        steps = [s for s in self.trace if s.unit is not None]  # reflex steps are not learned
        if self.learning and steps:
            units = [self.credit(step, r * self.discount ** (len(steps) - 1 - t))
                     for t, step in enumerate(steps)]
            for stream in {id(s.stream): s.stream for s in steps if s.stream is not None}.values():
                self._update(stream, r)
            if r > 0 and len(units) >= 2:
                self.chunk(steps[0].context, units, r)
        self.end_episode()

    def credit(self, step: TraceStep, target: float) -> SchemeUnit:
        """Instructionist + selectionist update for one step.

        Returns:
            The context-specific scheme that received the credit (merged or new).
        """
        matches = [(context_match(u.context, step.context), u) for u in self.learned
                   if u.action is step.action]
        score, unit = max(matches, key=lambda m: m[0], default=(0.0, None))
        if unit is None or score < self.merge_threshold:
            unit = SchemeUnit(context=step.context, action=step.action)
            unit.base_activation = 0.0
            self.learned.append(unit)
        self._update(unit, target)
        return unit

    def chunk(self, context: list[Node], units: list[SchemeUnit], r: float) -> Scheme:
        """Store a rewarded sequence of units as a behaviour stream (or reinforce an equal one)."""
        for stream in self.streams:
            if stream.action_stream == units and context_match(stream.context, context) >= self.merge_threshold:
                self._update(stream, r)
                return stream
        stream = Scheme(context=context, action_stream=list(units))
        stream.base_activation = 0.0
        self._update(stream, r)
        self.streams.append(stream)
        return stream

    def _update(self, scheme: Scheme, target: float) -> None:
        scheme.base_activation += self.learning_rate * (target - scheme.base_activation)

    def end_episode(self) -> None:
        """Forget the current trace and any running stream (learned schemes persist)."""
        self.trace = []
        self.active_stream = None
        self._stream_pos = 0
