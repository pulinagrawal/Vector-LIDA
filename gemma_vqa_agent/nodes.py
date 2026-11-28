"""Node types for the EmbeddingGemma 2 VQA agent.

Nodes are LIDA's unit of representation: everything the agent perceives or
builds is a :class:`lidapy.utils.Node` living in the CSM. Every node here carries
an EmbeddingGemma 2 feature vector, so any two nodes can be compared by cosine
similarity, whether they came from text (question, hypotheses) or from pixels
(periphery, fixations, regions).

=================  ===========================  ===================================
node               created by                   ``activation`` means
=================  ===========================  ===================================
QuestionNode       question detector            1.0 (task goal, stays all episode)
HypothesisNode     question detector            1.0 (a candidate answer)
PeripheryNode      periphery detector           1.0 (whole-scene context)
FixationNode       fovea detector               1.0 (fresh percept, then decays)
RegionNode         dorsal stream (not in CSM)   question relevance (saliency)
AnswerNode         ``support`` internal action  accumulated support; it is broadcast
                                                once it beats the task coalition
=================  ===========================  ===================================
"""
from __future__ import annotations

import numpy as np

from lidapy.utils import Node

#: Normalised image box ``(x0, y0, x1, y1)``, each coordinate in ``[0, 1]``.
Box = tuple[float, float, float, float]


class GemmaNode(Node):
    """A LIDA node with an optional (L2-normalised) EmbeddingGemma 2 feature vector.

    Unlike :class:`lidapy.utils.VectorNode`, this keeps features as numpy
    arrays and its :meth:`copy` does not mutate the original node.

    Args:
        content: Human-readable content / identity of the node. ``None`` (with no
            features) gives an *empty* node, e.g. ``FixationNode()``: in a scheme
            context it stands for "any node of this type".
        activation: Current activation (decays in the CSM).
        features: Embedding vector, or ``None`` for purely symbolic nodes.
        tags: Optional list of tags (LIDA ``Node`` convention).
        links: Optional list of ``Link`` s to other nodes (LIDA ``Node`` convention).
        base_activation: If given, sets ``base_activation``. The CSM's
            :class:`lidapy.utils.Decayable` keeps a node whose activation
            decays below threshold as long as its base activation stays above
            it, so this protects question/hypothesis nodes for a whole episode.
        **meta: Arbitrary node-specific attributes, stored in ``self.meta``
            (e.g. ``box``, ``cycle``, ``answer``).

    Attributes:
        kind: Short type label, used in logs and traces.
    """

    kind = "node"

    def __init__(self, content=None, activation=1.0, features=None, tags=None, links=None,
                 base_activation=None, **meta):
        super().__init__(content, activation, tags=tags, links=links)
        self.features = None if features is None else np.asarray(features, dtype=np.float32)
        if base_activation is not None:
            self.base_activation = base_activation
        self.meta = meta

    def similarity(self, other) -> float:
        """Similarity to another node, used by procedural-memory scheme matching.

        Args:
            other: Any node (or object with ``features`` / ``content``).

        Returns:
            Cosine similarity if both have features, otherwise ``1.0`` if the
            contents are equal and ``0.0`` if not.
        """
        f1 = self.features
        f2 = getattr(other, "features", None)
        if f1 is not None and f2 is not None:
            f2 = np.asarray(f2, dtype=np.float32)
            denom = float(np.linalg.norm(f1) * np.linalg.norm(f2))
            return float(f1 @ f2 / denom) if denom > 0 else 0.0
        return 1.0 if self.content == getattr(other, "content", None) else 0.0

    def copy(self):
        """Shallow-copy the node (features array shared, tags/links/meta copied).

        Feature vectors are never mutated in place, so sharing them is safe and
        avoids copying 768 floats per node.
        """
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        clone.tags = list(self.tags)
        clone.links = list(self.links)
        clone.meta = dict(self.meta)
        return clone

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.content!r}, a={self.activation:.3f})"


class QuestionNode(GemmaNode):
    """The episode's question, embedded with the retrieval *query* prompt."""
    kind = "question"


class HypothesisNode(GemmaNode):
    """One candidate answer.

    ``features`` embeds the hypothesis text (by default
    ``"<question> Answer: <choice>"``) so that it can be compared with fixations.
    ``meta['answer']`` holds the raw choice string.
    """
    kind = "hypothesis"

    @property
    def answer(self) -> str:
        """The candidate answer string."""
        return self.meta["answer"]


class FixationNode(GemmaNode):
    """What the fovea saw at one fixation (high acuity).

    ``features`` is the image embedding of the fovea crop. ``meta`` holds
    ``box`` (where the eye was) and ``cycle`` (the perception cycle, used only
    for labels). It enters the CSM at activation 1.0 and decays, so the most
    active fixation node is the most recent one.
    """
    kind = "fixation"


class RegionNode(GemmaNode):
    """A saccade target in the dorsal stream (never added to the CSM).

    ``features`` embed a preview of the region; ``activation`` is its question
    relevance. ``meta['box']`` is the region, and ``meta['source']`` says where
    the preview came from: ``"periphery"`` (a *look* target, low resolution) or
    ``"fovea"`` (a *zoom* target, high resolution).
    """
    kind = "region"

    @property
    def box(self) -> Box:
        """The region as a normalised box."""
        return self.meta["box"]

    @property
    def source(self) -> str:
        """``"periphery"`` (look target) or ``"fovea"`` (zoom target)."""
        return self.meta["source"]


class PeripheryNode(GemmaNode):
    """Low-resolution embedding of the whole image: the overall scene context."""
    kind = "periphery"


class AnswerNode(GemmaNode):
    """A CSM structure that says "the answer is ``meta['answer']``".

    It is created and strengthened only by the ``support`` internal actions.
    ``features`` are the supported hypothesis's embedding, ``links`` join it to the
    hypothesis node and every cue node that has supported it, and
    ``activation`` is the accumulated support. Ordinary CSM decay weakens it
    when support stops.
    """
    kind = "answer"

    @property
    def answer(self) -> str:
        """The answer this structure stands for."""
        return self.meta["answer"]
