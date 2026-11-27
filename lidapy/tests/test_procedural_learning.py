"""Tests for lidapy.procedural_learning and lidapy.internal_actions.

Contexts are plain symbolic nodes and actions are plain strings, to show the
machinery is task-agnostic.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lidapy.csm import CurrentSituationalModel  # noqa: E402
from lidapy.internal_actions import InternalAction, is_internal  # noqa: E402
from lidapy.procedural_learning import (LearningProceduralMemory, Reflex,  # noqa: E402
                                        TYPE_MATCH, context_match)
from lidapy.ps import SchemeUnit  # noqa: E402
from lidapy.utils import Node  # noqa: E402


def state(name):
    """A symbolic context node."""
    return Node(name, 1.0)


def fresh_selections(pm, context, n=5):
    """Select ``n`` times, each in a fresh episode."""
    out = []
    for _ in range(n):
        out.append(pm.select(context))
        pm.end_episode()
    return out


def test_internal_action_adds_nodes_to_csm():
    """An internal action's returned nodes land in the CSM; it is recognised as internal."""
    csm = CurrentSituationalModel()
    act = InternalAction("note", lambda csm, nodes: [Node(f"noted:{nodes[0].content}", 1.0)])
    added = act.execute(csm, [state("A")])
    assert is_internal(act) and not is_internal("left")
    assert [n.content for n in added] == ["noted:A"]
    assert any(n.content == "noted:A" for n in csm.nodes)


def test_context_match_is_type_aware():
    """Context nodes only match broadcast nodes of the same type."""
    class Other(Node):
        pass
    assert context_match([state("A")], [state("A")]) == 1.0
    assert context_match([state("A")], [Other("A", 1.0)]) == 0.0
    assert context_match([], [state("A")]) == 0.5
    assert context_match([Other(None, 0.0)], [Other("x", 1.0)]) == TYPE_MATCH    # type only: small, non-zero
    assert context_match([Other(None, 0.0), state("A")], [state("A")]) == 0.5


def test_actions_need_their_expected_node_types():
    """A scheme is only selectable (or explorable) when the broadcast shares a node type with its context."""
    class Clue(Node):
        def __init__(self, content=None, activation=1.0):
            super().__init__(content, activation)
    pm = LearningProceduralMemory(["wander", SchemeUnit(context=[Clue()], action="follow")], epsilon=1.0, seed=0)
    assert set(fresh_selections(pm, [state("A")], n=20)) == {"wander"}
    assert "follow" in fresh_selections(pm, [state("A"), Clue("c", 1.0)], n=20)
    only = LearningProceduralMemory([SchemeUnit(context=[Clue()], action="follow")], seed=0)
    assert only.select([state("A")]) is None and only.trace == []


def test_reward_creates_and_reinforces_context_specific_scheme():
    """A rewarded step creates a context-specific scheme that then wins selection there."""
    pm = LearningProceduralMemory(["left", "right"], epsilon=0.0, seed=0)
    pm.trace.clear()
    pm._record([state("A")], "right", pm.innate[1], None)
    pm.reward(1.0)
    assert len(pm.learned) == 1 and pm.learned[0].action == "right"
    assert pm.learned[0].base_activation > 0
    assert fresh_selections(pm, [state("A")]) == ["right"] * 5


def test_punished_scheme_is_avoided_and_merged_not_duplicated():
    """Repeated experience in the same context merges into one scheme; punishment lowers it."""
    pm = LearningProceduralMemory(["left", "right"], epsilon=0.0, seed=0)
    for _ in range(3):
        pm._record([state("A")], "left", pm.innate[0], None)
        pm.reward(-1.0)
    assert len(pm.learned) == 1 and pm.learned[0].base_activation < 0
    assert fresh_selections(pm, [state("A")]) == ["right"] * 5


def test_reflex_overrides_and_is_not_learned():
    """Reflexes fire on their precondition and leave no learned scheme behind."""
    pm = LearningProceduralMemory(["left"], reflexes=[Reflex(lambda ns: ns[0].content == "goal", "stop")])
    assert pm.select([state("goal")]) == "stop"
    pm.reward(1.0)
    assert pm.learned == []


def run_corridor(pm, episodes, rng):
    """Two-step task: in 'start' do 'x', then in 'mid' do 'y' to get +1; anything else -1."""
    wins = 0
    for _ in range(episodes):
        first = pm.select([state("start")])
        if first == "x":
            second = pm.select([state("mid")])
            r = 1.0 if second == "y" else -1.0
        else:
            r = -1.0
        wins += r > 0
        pm.reward(r)
    return wins / episodes


def test_training_beats_random_and_chunks_a_stream():
    """After training, the greedy policy solves the corridor; success is chunked into a stream."""
    rng = random.Random(0)
    pm = LearningProceduralMemory(["x", "y", "z"], epsilon=0.2, seed=1)
    run_corridor(pm, 200, rng)
    assert pm.streams, "a rewarded two-step episode should produce a behaviour stream"
    assert [u.action for u in pm.streams[0].action_stream] == ["x", "y"]

    pm.learning = False
    assert run_corridor(pm, 50, rng) == 1.0

    untrained = LearningProceduralMemory(["x", "y", "z"], seed=2)
    untrained.learning = False
    assert run_corridor(untrained, 300, rng) < 0.3  # random: about 1/9


def test_stream_runs_in_order_and_is_abandoned_on_context_mismatch():
    """A selected stream proposes its units in order and stops when the context diverges."""
    pm = LearningProceduralMemory(["x", "y", "z"], epsilon=0.0, seed=0)
    pm._record([state("start")], "x", pm.innate[0], None)
    pm._record([state("mid")], "y", pm.innate[1], None)
    pm.reward(1.0)
    pm.learning = False

    assert pm.select([state("start")]) == "x" and pm.active_stream is not None
    assert pm.select([state("mid")]) == "y"
    pm.end_episode()

    assert pm.select([state("start")]) == "x"
    pm.select([state("elsewhere")])          # unit 2 expects 'mid' -> abandoned
    assert pm.active_stream is None

