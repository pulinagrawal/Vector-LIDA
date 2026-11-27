"""Tests for the generic lidapy.associative_memory.ContextualAssociativeMemory.

These use plain vectors and symbols only (no VQA or embedding model), to show
that the memory is task-agnostic.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lidapy.associative_memory import (AssociationNode, ContextualAssociativeMemory,  # noqa: E402
                                       default_similarity)
from lidapy.pam import PerceptualAssociativeMemory  # noqa: E402
from lidapy.utils import Node, VectorNode  # noqa: E402


def v(*xs):
    """Shorthand for a float32 numpy vector."""
    return np.array(xs, dtype=np.float32)


def test_default_similarity_vectors_nodes_and_symbols():
    """Cosine for vectors/vector nodes, equality for symbols, 0 for mixed kinds."""
    assert abs(default_similarity(v(1, 0), v(1, 0)) - 1.0) < 1e-6
    assert abs(default_similarity(v(1, 0), v(0, 1))) < 1e-6
    assert default_similarity(VectorNode("a", 1, features=v(1, 1)), v(2, 2)) > 0.999
    assert default_similarity("left", "left") == 1.0 and default_similarity("left", "up") == 0.0
    assert default_similarity(v(1, 0), "left") == 0.0


def test_recall_requires_matching_context_and_stimulus():
    """Recall needs both context and stimulus above threshold; no context means no recall."""
    mem = ContextualAssociativeMemory(context_threshold=0.9, stimulus_threshold=0.9)
    mem.associate(context="find-key", stimulus=v(1, 0, 0), content="key")
    mem.associate(context="find-door", stimulus=v(1, 0, 0), content="door")
    mem.associate(context="find-key", stimulus=v(0, 1, 0), content="lamp")

    hits = mem.recall(v(0.99, 0.05, 0), context="find-key")
    assert [h.content for h in hits] == ["key"]
    assert isinstance(hits[0], AssociationNode) and hits[0].scores["context"] == 1.0
    assert mem.recall(v(1, 0, 0), context=None) == []


def test_context_can_be_ignored_and_actions_can_gate():
    """context_threshold=None ignores context; action_threshold gates on last_action."""
    mem = ContextualAssociativeMemory(context_threshold=None, stimulus_threshold=0.5,
                                      action_threshold=1.0)
    mem.associate(None, v(1, 0), "fell-in-hole", last_action="down")
    mem.associate(None, v(1, 0), "reached-goal", last_action="right")
    assert [h.content for h in mem.recall(v(1, 0), last_action="right")] == ["reached-goal"]


def test_pam_cue_uses_set_context_or_provider_and_learn_reinforces():
    """PAM cues use set_context or a context_provider; learn() reinforces broadcast recalls."""
    mem = ContextualAssociativeMemory(context_threshold=0.9, stimulus_threshold=0.9)
    a = mem.associate(v(0, 1), v(1, 0), "cat")
    pam = PerceptualAssociativeMemory(memory=mem)
    probe = VectorNode("glimpse", 1.0, features=v(1, 0))

    assert pam.cue([probe]) == []                     # no context yet
    mem.set_context(v(0, 1))
    [hit] = pam.cue([probe])
    assert hit.content == "cat" and abs(hit.activation - 1.0) < 1e-6

    mem.context_provider = lambda: (v(1, 0), None)    # provider overrides set_context
    assert pam.cue([probe]) == []

    mem.learn([hit, Node("other", 1.0)])
    assert abs(a.strength - 1.1) < 1e-6


def test_capacity_evicts_weakest_and_top_k():
    """Over capacity the weakest association is evicted; top_k limits recall results."""
    mem = ContextualAssociativeMemory(context_threshold=None, stimulus_threshold=0.0,
                                      max_items=2, top_k=1)
    mem.associate(None, v(1, 0), "weak", strength=0.1)
    mem.associate(None, v(1, 0), "strong", strength=2.0)
    mem.associate(None, v(1, 0), "mid", strength=1.0)
    assert sorted(a.content for a in mem.associations) == ["mid", "strong"]
    assert [h.content for h in mem.recall(v(1, 0))] == ["strong"]
