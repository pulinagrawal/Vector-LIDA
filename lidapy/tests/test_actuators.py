"""Tests for lidapy.actuators.MotorPlan."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lidapy.actuators import MotorPlan  # noqa: E402


def test_regular_policy_receives_dorsal_update_and_tracks_command():
    calls = []

    def move(dorsal_update, broadcast):
        calls.append(dorsal_update)
        return {"move": dorsal_update[0]}

    plan = MotorPlan("move-plan", move)

    assert plan.get_current_command() is None
    assert plan.emit_command(["left"]) == {"move": "left"}
    assert plan.get_current_command() == {"move": "left"}
    assert calls == [["left"]]


def test_empty_regular_plan_update_clears_stale_command():
    plan = MotorPlan("move-plan", lambda dorsal_update, broadcast: {"move": dorsal_update[0]})
    plan.emit_command(["left"])

    assert plan.emit_command([]) is None
    assert plan.emit_command(None) is None
    assert plan.get_current_command() is None


def test_broadcast_policy_receives_dorsal_update_and_broadcast():
    seen = []

    def policy(dorsal_update, broadcast):
        seen.append((dorsal_update, broadcast))
        return {"target": broadcast[0]}

    plan = MotorPlan("look", policy)
    dorsal = ("region-a", "region-b")
    broadcast = ("cue-a", "cue-b")

    assert plan.emit_command(dorsal, broadcast) == {"target": "cue-a"}
    assert seen == [(list(dorsal), list(broadcast))]


@pytest.mark.parametrize("dorsal_update,broadcast", [
    ([], []),
    (None, None),
])
def test_empty_broadcast_plan_update_is_a_no_op(dorsal_update, broadcast):
    plan = MotorPlan(
        "look",
        lambda dorsal_update, broadcast: {"target": broadcast[0]},
    )

    assert plan.emit_command(dorsal_update, broadcast) is None
    assert plan.get_current_command() is None


@pytest.mark.parametrize("dorsal_update,broadcast", [
    ([], ["cue"]),
    ([{"region": 1}], []),
])
def test_broadcast_plan_runs_when_either_input_is_present(dorsal_update, broadcast):
    plan = MotorPlan(
        "look",
        lambda dorsal_update, broadcast: {
            "dorsal": dorsal_update,
            "broadcast": broadcast,
        },
    )

    command = plan.emit_command(dorsal_update, broadcast)

    assert command == {"dorsal": list(dorsal_update or []),
                       "broadcast": list(broadcast or [])}


def test_generator_policy_takes_same_arguments_and_accepts_sent_updates():
    def policy(dorsal_update, broadcast):
        while True:
            dorsal_update, broadcast = yield {"dorsal": dorsal_update, "broadcast": broadcast}

    plan = MotorPlan("generator", policy)

    assert plan.emit_command(["target"], ["cue"]) == {
        "dorsal": ["target"],
        "broadcast": ["cue"],
    }
    assert plan.emit_command(["next"], ["new-cue"]) == {
        "dorsal": ["next"],
        "broadcast": ["new-cue"],
    }


def test_policy_must_emit_a_dictionary():
    plan = MotorPlan("bad", lambda dorsal_update, broadcast: "left")

    with pytest.raises(ValueError, match="emitted command left which is not a dictionary"):
        plan.emit_command(["region"])

    assert plan.get_current_command() == "left"


def test_repr_and_configuration():
    def policy(dorsal_update, broadcast):
        return {}

    plan = MotorPlan("named-plan", policy)

    assert plan.name == "named-plan"
    assert plan.policy is policy
    assert repr(plan) == "MotorPlan(name=named-plan, policy=policy)"
