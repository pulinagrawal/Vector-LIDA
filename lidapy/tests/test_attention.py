"""Tests for the attentional blink in lidapy.acs.AttentionCodelet and lidapy.global_workspace.GlobalWorkspace."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lidapy.acs import AttentionCodelet  # noqa: E402
from lidapy.actuators import MotorPlan  # noqa: E402
from lidapy.csm import CurrentSituationalModel  # noqa: E402
from lidapy.global_workspace import GlobalWorkspace  # noqa: E402
from lidapy.ps import ProceduralMemory, ProceduralSystem  # noqa: E402
from lidapy.utils import Node  # noqa: E402


def focus_on(content):
    """A focus function selecting the CSM node with the given content."""
    return lambda csm: [[n for n in csm.get_all_nodes() if n.content == content]]


@pytest.fixture(params=[
    (AttentionCodelet, GlobalWorkspace),
])
def classes(request):
    return request.param


def workspace(refractory_cycles, classes):
    csm = CurrentSituationalModel()
    csm.add_node(Node("strong", 1.0))
    csm.add_node(Node("weak", 0.5))
    codelet_class, workspace_class = classes
    codelets = [codelet_class(focus_on(c), refractory_cycles, name=c) for c in ("strong", "weak")]
    return csm, workspace_class(attention_codelets=codelets)


def winners(gw, csm, n):
    return [gw.run(csm).attention_codelet.name for _ in range(n)]


def test_without_refractoriness_the_strongest_always_wins(classes):
    csm, gw = workspace(refractory_cycles=0, classes=classes)
    assert winners(gw, csm, 4) == ["strong"] * 4


def test_refractory_codelet_lets_other_concerns_win(classes):
    """After winning, a codelet sits out its refractory period, so concerns take turns."""
    csm, gw = workspace(refractory_cycles=1, classes=classes)
    assert winners(gw, csm, 4) == ["strong", "weak", "strong", "weak"]


def test_blink_when_every_codelet_is_refractory(classes):
    """If all codelets are refractory, nothing is broadcast that cycle."""
    csm, gw = workspace(refractory_cycles=2, classes=classes)
    assert winners(gw, csm, 2) == ["strong", "weak"]
    assert gw.run(csm) is None
    assert winners(gw, csm, 1) == ["strong"]


def test_winner_is_consumed_and_reset_ends_refractoriness(classes):
    csm, gw = workspace(refractory_cycles=2, classes=classes)
    first = gw.run(csm)
    assert first not in gw.coalitions
    gw.reset()
    assert gw.coalitions == [] and winners(gw, csm, 1) == ["strong"]


def test_default_period_broadcasts_and_withdraws_stale_coalitions():
    csm = CurrentSituationalModel()
    csm.add_node(Node("strong", 1.0))
    codelet = AttentionCodelet(focus_on("strong"))
    broadcasts = []

    class Receiver:
        def receive_broadcast(self, coalition):
            broadcasts.append(coalition)

    gw = GlobalWorkspace([codelet], [Receiver()])
    gw.receive_coalition(*codelet.run(csm))
    winner = gw.run(csm)
    assert broadcasts == [winner]
    assert codelet.refractory == 2
    assert gw.run(csm) is None
    assert gw.run(csm) is None
    assert gw.run(csm) is not None
    assert len(broadcasts) == 2
    assert gw._decayable_items is gw.coalitions


def test_procedural_selection_skips_blink_and_resumes():
    csm = CurrentSituationalModel()
    csm.add_node(Node("strong", 1.0))
    gw = GlobalWorkspace([AttentionCodelet(focus_on("strong"), refractory_cycles=1)])
    action = MotorPlan("action", lambda dorsal_update, broadcast: {})
    procedural = ProceduralSystem(ProceduralMemory(actions=[action], learning=False), learning=False)

    assert procedural.run(gw.run(csm)) is not None
    assert procedural.run(gw.run(csm)) is None
    assert procedural.run(gw.run(csm)) is not None


def test_stale_coalition_cannot_win_on_final_refractory_tick():
    csm = CurrentSituationalModel()
    csm.add_node(Node("strong", 1.0))
    codelet = AttentionCodelet(focus_on("strong"), refractory_cycles=1)
    gw = GlobalWorkspace([codelet])
    gw.receive_coalition(*codelet.run(csm))

    assert gw.run(csm) is not None
    assert gw.run(csm) is None
    assert gw.run(csm) is not None


def test_focus_function_can_target_multiple_coalitions():
    """Each non-empty node list from the focus function becomes its own coalition."""
    csm = CurrentSituationalModel()
    csm.add_node(Node("strong", 1.0))
    csm.add_node(Node("weak", 0.5))
    by_content = lambda csm: [[n] for n in csm.get_all_nodes()] + [[]]  # noqa: E731
    codelet = AttentionCodelet(by_content, refractory_cycles=1)
    coalitions = codelet.run(csm)
    assert sorted(c.nodes[0].content for c in coalitions) == ["strong", "weak"]

    gw = GlobalWorkspace([codelet])
    winner = gw.run(csm)
    assert winner.nodes[0].content == "strong"
    assert [c.nodes[0].content for c in gw.coalitions] == ["weak"]
    assert gw.run(csm) is None  # the sibling is withdrawn while its codelet is refractory
    assert gw.coalitions == []


@pytest.mark.parametrize("focus", [
    lambda csm: csm.get_all_nodes(),          # a plain node list
    lambda csm: (csm.get_all_nodes(), None),  # the old (nodes, activation) return
])
def test_focus_function_must_return_a_list_of_node_lists(focus):
    csm = CurrentSituationalModel()
    csm.add_node(Node("strong", 1.0))
    with pytest.raises(TypeError, match="list of node lists"):
        AttentionCodelet(focus).run(csm)
