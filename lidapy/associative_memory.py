"""Generic context-conditioned associative memory for PAM.

Each stored association is a task-agnostic record::

    (context, stimulus[, last_action]) -> content

* ``context``     – what the agent was attending to or trying to do
                    (a goal, question, task, internal state ...)
* ``stimulus``    – what it perceived (a glimpse, an observation ...)
* ``last_action`` – optional: the action that led to this stimulus
* ``content``     – what the association evokes (a label, answer, category,
                    expected outcome ... anything)

When PAM cues the memory with a stimulus node, under the memory's current
context or one passed explicitly, it returns :class:`AssociationNode` s whose
activation is::

    strength * sim(context) * sim(stimulus) [* sim(last_action)]

Each similarity must clear its threshold, or the association is not recalled.

Nothing here is task specific. Contexts, stimuli and actions may be numpy
vectors, objects with a ``features`` vector (e.g. :class:`lidapy.utils.VectorNode`),
numeric lists/tuples, or any value that supports ``==``. The default
similarity is cosine for vector-like values and equality otherwise, and each
field's similarity can be replaced.

Example: a navigation agent that remembers what happened after each move::

    mem = ContextualAssociativeMemory(context_threshold=None,   # ignore context
                                      stimulus_threshold=0.95,
                                      action_threshold=1.0)     # exact action match
    pam = PerceptualAssociativeMemory(memory=mem)
    mem.associate(context=None, stimulus=obs_vec, content="fell-in-hole",
                  last_action="down")
    ...
    mem.set_context(None, last_action="down")
    recalled = pam.cue([VectorNode("obs", 1.0, features=new_obs_vec)])

Integration with the rest of lidapy:

* :class:`lidapy.pam.PerceptualAssociativeMemory` calls
  :meth:`ContextualAssociativeMemory.find_associated_nodes` for every node
  that sensory memory produces, and appends the recalled nodes to the percept.
* ``PerceptualAssociativeMemory.receive_broadcast`` calls :meth:`learn` with
  the broadcast coalition's nodes. Recalled associations that reached
  consciousness are reinforced. This only happens if the sensory system is
  registered as a Global Workspace broadcast receiver.
* :meth:`decay` is never called automatically; call it yourself (e.g. once
  per cycle or episode) if associations should fade.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lidapy.memory import Memory
from lidapy.utils import Node, get_logger

logger = get_logger(__name__)

#: A similarity function ``(stored_value, query_value) -> float``; higher is more similar.
Similarity = Callable[[Any, Any], float]


def _as_vector(x):
    """Return ``x`` as a vector if it is vector-like, else ``None``.

    Vector-like means: a numpy array, an object with a non-``None``
    ``features`` attribute (e.g. ``VectorNode``), or a non-empty list/tuple of
    numbers.
    """
    if isinstance(x, np.ndarray):
        return x
    features = getattr(x, "features", None)
    if features is not None:
        return np.asarray(features, dtype=np.float32)
    if isinstance(x, (list, tuple)) and x and all(isinstance(v, (int, float, np.number)) for v in x):
        return np.asarray(x, dtype=np.float32)
    return None


def default_similarity(a, b) -> float:
    """Compare two values of any kind.

    Args:
        a: A stored value (context, stimulus or action).
        b: A query value.

    Returns:
        If both are vector-like (see :func:`_as_vector`): their cosine
        similarity (``0.0`` if either is a zero vector). If exactly one is:
        ``0.0``. Otherwise: ``1.0`` if ``a == b``, else ``0.0``.
    """
    va, vb = _as_vector(a), _as_vector(b)
    if va is not None and vb is not None:
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        return float(va @ vb / denom) if denom > 0 else 0.0
    if va is not None or vb is not None:
        return 0.0
    return 1.0 if a == b else 0.0


@dataclass(eq=False)
class Association:
    """One stored ``(context, stimulus[, last_action]) -> content`` record.

    ``eq=False`` gives identity semantics, so two associations with equal
    fields are still distinct memories and can be strengthened independently.

    Attributes:
        context: Situation the association was formed in. ``None`` means "no
            context". If the memory checks context, a ``None`` context never
            matches.
        stimulus: What was perceived.
        content: What the association evokes when recalled.
        last_action: Action that preceded the stimulus (optional). If the
            memory checks actions, ``None`` never matches.
        strength: Multiplies recall activation. It is raised by :meth:`ContextualAssociativeMemory.learn`
            and scaled by :meth:`ContextualAssociativeMemory.decay`, and it
            decides eviction order.
        meta: Free-form extra data passed through ``associate(**meta)``.
    """
    context: Any
    stimulus: Any
    content: Any
    last_action: Any = None
    strength: float = 1.0
    meta: dict = field(default_factory=dict)


class AssociationNode(Node):
    """Node produced when an association is recalled.

    Args:
        association: The recalled record. It is kept as ``self.association``,
            so learning can strengthen the stored memory through the node.
        activation: Recall activation (strength x the similarity scores).
        scores: Per-field similarities that were computed, e.g.
            ``{"context": 0.97, "stimulus": 0.93}``.

    Attributes:
        content: ``association.content``.
        features: The stored stimulus as a vector, or ``None`` if it is not
            vector-like. This lets the node take part in vector similarity
            (e.g. scheme-context matching).
        base_activation: ``association.strength``. It keeps strong recalls
            alive in a decaying CSM.
    """

    def __init__(self, association: Association, activation: float, scores: dict):
        super().__init__(association.content, activation, tags=["pam", "association"])
        self.association = association
        self.scores = scores
        self.features = _as_vector(association.stimulus)
        self.base_activation = association.strength

    def similarity(self, other_node) -> float:
        """Vector similarity to ``other_node`` if this node has features, else content equality."""
        if self.features is not None:
            return default_similarity(self.features, other_node)
        return default_similarity(self.content, getattr(other_node, "content", None))

    def __repr__(self) -> str:
        return f"AssociationNode({self.content!r}, a={self.activation:.3f})"


class ContextualAssociativeMemory(Memory):
    """PAM memory of ``(context, stimulus[, last_action]) -> content`` associations.

    Recall checks the fields in order: context (if enabled), then last action
    (if enabled), then stimulus. If any field's similarity falls below its
    threshold, the association is skipped. The recall activation is
    ``strength`` times the product of the computed similarities.

    Args:
        context_threshold: Minimum context similarity to recall. ``None``
            ignores context entirely.
        stimulus_threshold: Minimum stimulus similarity to recall.
        action_threshold: Minimum last-action similarity. ``None`` (the
            default) ignores actions entirely.
        similarity: Default similarity for all fields (see :func:`default_similarity`).
        context_similarity: Override for comparing contexts.
        stimulus_similarity: Override for comparing stimuli.
        action_similarity: Override for comparing actions.
        stimulus_of: Maps a cueing node to its stimulus value. The default is
            the node itself, so vector nodes compare by ``features``.
        accepts: Predicate choosing which cueing nodes may trigger recall. The
            default accepts every node except ``AssociationNode`` s, so
            recalled memories do not cue further recalls.
        top_k: Return at most this many associations per cue (``None``: all).
        max_items: Capacity. When it is exceeded, the weakest associations are
            evicted.
        reinforcement: Strength added by :meth:`learn` to each recalled
            association that was broadcast.
        decay_rate: Strength multiplier applied by :meth:`decay`.
        context_provider: Optional zero-argument callable returning
            ``(context, last_action)``, evaluated at cue time. It overrides
            :meth:`set_context`. Use it when the context only becomes known
            during perception, e.g. a question embedded by a feature detector
            in the same cycle.

    Attributes:
        associations: Stored :class:`Association` s, in storage order (until
            an eviction re-sorts them by strength).
        context: Context set by :meth:`set_context`.
        last_action: Last action set by :meth:`set_context`.
    """

    def __init__(self, context_threshold: float | None = 0.9, stimulus_threshold: float = 0.9,
                 action_threshold: float | None = None,
                 similarity: Similarity = default_similarity,
                 context_similarity: Similarity | None = None,
                 stimulus_similarity: Similarity | None = None,
                 action_similarity: Similarity | None = None,
                 stimulus_of: Callable[[Node], Any] = lambda node: node,
                 accepts: Callable[[Node], bool] | None = None,
                 top_k: int | None = None, max_items: int = 10_000,
                 reinforcement: float = 0.1, decay_rate: float = 1.0,
                 context_provider: Callable[[], tuple[Any, Any]] | None = None):
        self.associations: list[Association] = []
        self.context_threshold = context_threshold
        self.stimulus_threshold = stimulus_threshold
        self.action_threshold = action_threshold
        self.context_similarity = context_similarity or similarity
        self.stimulus_similarity = stimulus_similarity or similarity
        self.action_similarity = action_similarity or similarity
        self.stimulus_of = stimulus_of
        self.accepts = accepts or (lambda node: not isinstance(node, AssociationNode))
        self.top_k = top_k
        self.max_items = max_items
        self.reinforcement = reinforcement
        self.decay_rate = decay_rate
        self.context_provider = context_provider
        self.context: Any = None
        self.last_action: Any = None
        self.logger = get_logger(self.__class__.__name__)

    # -- situational state ---------------------------------------------------
    def set_context(self, context: Any = None, last_action: Any = None) -> None:
        """Set the context and last action used by :meth:`find_associated_nodes`.

        Ignored while a ``context_provider`` is configured.
        """
        self.context = context
        self.last_action = last_action

    def current_context(self) -> tuple[Any, Any]:
        """The ``(context, last_action)`` that cues are evaluated under right now."""
        if self.context_provider is not None:
            return self.context_provider()
        return self.context, self.last_action

    # -- writing -------------------------------------------------------------
    def associate(self, context: Any, stimulus: Any, content: Any, last_action: Any = None,
                  strength: float = 1.0, **meta) -> Association:
        """Create and store a new association.

        Args:
            context: Situation the association belongs to.
            stimulus: What was perceived.
            content: What recalling it should evoke.
            last_action: Action that preceded the stimulus (optional).
            strength: Initial strength.
            **meta: Extra data kept in ``Association.meta``.

        Returns:
            The stored :class:`Association`.
        """
        association = Association(context, stimulus, content, last_action, strength, meta)
        self.store(association)
        return association

    def store(self, node):
        """Store an :class:`Association`, or a list/tuple of them.

        Named ``store`` (and the argument ``node``) to satisfy the
        :class:`lidapy.memory.Memory` interface. Evicts the weakest
        associations if ``max_items`` is exceeded.

        Raises:
            TypeError: If anything other than an ``Association`` is passed.
        """
        items = node if isinstance(node, (list, tuple)) else [node]
        for item in items:
            if not isinstance(item, Association):
                raise TypeError(f"ContextualAssociativeMemory stores Association objects, got {type(item)}")
            self.associations.append(item)
        if len(self.associations) > self.max_items:
            self.associations.sort(key=lambda a: a.strength, reverse=True)
            del self.associations[self.max_items:]

    # -- reading ---------------------------------------------------------------
    def recall(self, stimulus: Any, context: Any = None, last_action: Any = None) -> list[AssociationNode]:
        """Find the associations that match a stimulus in a given context.

        Args:
            stimulus: Query stimulus (vector, vector node, or symbol).
            context: Query context. Only checked if ``context_threshold`` is set.
            last_action: Query action. Only checked if ``action_threshold`` is set.

        Returns:
            Matching :class:`AssociationNode` s, strongest activation first,
            truncated to ``top_k``.
        """
        results = []
        for a in self.associations:
            scores = {}
            if self.context_threshold is not None:
                scores["context"] = (self.context_similarity(a.context, context)
                                     if a.context is not None and context is not None else 0.0)
                if scores["context"] < self.context_threshold:
                    continue
            if self.action_threshold is not None:
                scores["action"] = (self.action_similarity(a.last_action, last_action)
                                    if a.last_action is not None and last_action is not None else 0.0)
                if scores["action"] < self.action_threshold:
                    continue
            scores["stimulus"] = self.stimulus_similarity(a.stimulus, stimulus)
            if scores["stimulus"] < self.stimulus_threshold:
                continue
            results.append(AssociationNode(a, a.strength * float(np.prod(list(scores.values()))), scores))
        results.sort(key=lambda n: n.activation, reverse=True)
        return results[:self.top_k] if self.top_k is not None else results

    def find_associated_nodes(self, node) -> list[AssociationNode]:  # type: ignore[override]
        """PAM cue hook: recall from ``node`` under :meth:`current_context`.

        Args:
            node: A node from sensory memory.

        Returns:
            Recalled nodes. The list is empty if the memory is empty or
            ``accepts(node)`` is false.
        """
        if not self.associations or not self.accepts(node):
            return []
        context, last_action = self.current_context()
        return self.recall(self.stimulus_of(node), context, last_action)

    # -- learning --------------------------------------------------------------
    def learn(self, nodes):
        """Selectionist reinforcement of recalled associations that reached consciousness.

        Args:
            nodes: Nodes of the broadcast coalition. Each ``AssociationNode``
                among them adds ``reinforcement`` to its association's strength.
                Other nodes are ignored.
        """
        for node in nodes or []:
            if isinstance(node, AssociationNode):
                node.association.strength += self.reinforcement

    def decay(self):
        """Multiply every association's strength by ``decay_rate``.

        This is never called automatically. Nothing is removed: weak
        associations simply recall more weakly, and they are evicted first
        when capacity runs out.
        """
        if self.decay_rate != 1.0:
            for a in self.associations:
                a.strength *= self.decay_rate

    def __len__(self):
        """Number of stored associations."""
        return len(self.associations)
