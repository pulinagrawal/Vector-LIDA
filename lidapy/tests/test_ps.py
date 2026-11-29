"""Tests for scheme context matching and behavior streams in lidapy.ps."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lidapy.ps import ActionSelection, Behavior, Scheme, SchemeUnit  # noqa: E402
from lidapy.utils import Node  # noqa: E402


class Symbol(Node):
    """A node that is similar to another only if their contents are equal."""

    def __init__(self, content=None, activation=1.0):
        super().__init__(content, activation)

    def similarity(self, other):
        return 1.0 if self.content is not None and self.content == other.content else 0.0


class Other(Symbol):
    pass


class FakeCoalition:
    def __init__(self, nodes):
        self.nodes = list(nodes)

    def get_nodes(self):
        return self.nodes


def score(context, nodes):
    return SchemeUnit(context=context, action="act").get_context_match_score(FakeCoalition(nodes))


def test_type_match_is_added_to_similarity():
    t = Scheme.type_match
    assert score([Symbol()], [Symbol("a")]) == pytest.approx(t)            # empty node: type only
    assert score([Symbol()], [Other("a")]) == pytest.approx(0.0)           # wrong type: nothing
    assert score([Symbol("a")], [Symbol("a")]) == pytest.approx(1.0 + t)   # similarity + type
    assert score([Symbol("a")], [Other("a")]) == pytest.approx(1.0)        # similarity alone
    # fit t/2 (Other missing), coverage t (the one broadcast node is accounted for)
    assert score([Symbol(), Other()], [Symbol("a")]) == pytest.approx(3 * t / 4)


class Third(Symbol):
    pass


def test_scheme_that_accounts_for_the_whole_broadcast_wins():
    """A context that is a subset of the broadcast fits fully but covers less, so the exact match wins."""
    t = Scheme.type_match
    broadcast = [Symbol("a"), Other("b"), Third("c")]
    subset = score([Symbol(), Other()], broadcast)
    exact = score([Symbol(), Other(), Third()], broadcast)
    assert exact == pytest.approx(t)
    assert subset == pytest.approx((t + 2 * t / 3) / 2)
    assert exact > subset


def stream(*actions):
    return Scheme(action_stream=[SchemeUnit(action=a) for a in actions])


def test_behavior_tracks_its_stream():
    behavior = Behavior(stream("a", "b", "c"), FakeCoalition([Symbol("x")]))
    assert behavior.find_action() == "a"
    assert behavior.find_action() == "a"          # finding the action does not move the stream
    assert behavior.advance() and behavior.find_action() == "b"
    assert behavior.advance() and behavior.find_action() == "c"
    assert not behavior.advance() and behavior.is_finished() and behavior.find_action() is None
    behavior.restart()
    assert behavior.find_action() == "a"


def test_behavior_flattens_nested_streams():
    nested = Scheme(action_stream=[SchemeUnit(action="a"), stream("b", "c")])
    assert Behavior(nested, FakeCoalition([Symbol("x")])).stream == ["a", "b", "c"]


def test_action_selection_continues_a_stream_until_it_finishes():
    coalition = FakeCoalition([Symbol("x")])
    acs = ActionSelection()
    long = Behavior(stream("a", "b"), coalition)
    assert acs.run(long) is long and long.find_action() == "a"
    other = Behavior(stream("z"), coalition)
    other.activation = 10.0                                  # a stronger competitor does not interrupt
    assert acs.run(other) is long and long.find_action() == "b"
    single = Behavior(stream("y"), coalition)
    selected = acs.run(single)                               # the stream is finished: select again
    assert selected is other and selected.find_action() == "z"


def test_single_action_behavior():
    behavior = Behavior(SchemeUnit(action="a"), FakeCoalition([Symbol("x")]))
    assert behavior.stream == ["a"] and behavior.find_action() == "a"
