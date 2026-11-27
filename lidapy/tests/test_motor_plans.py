"""MotorPlan policies: a plain function emits one command and ends; a generator one per yield."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402

from lidapy.actuators import MotorPlan  # noqa: E402
from lidapy.sms import MotorPlanExecution  # noqa: E402


def one_shot(dorsal_update, broadcast):
    yield {"eye": dorsal_update[0]}


def test_plain_policy_emits_one_command_and_ends():
    plan = MotorPlan("step", lambda d, b: {"legs": d[0]})
    assert plan.emit_command([0]) == {"legs": 0}
    with pytest.raises(StopIteration):
        plan.emit_command([1])
    assert plan.emit_command([2]) == {"legs": 2}       # selected again: a fresh run


def test_generator_policy_gets_same_arguments_and_ends():
    plan = MotorPlan("look", lambda d, b: (yield {"eye": (d[0], b[0])}))
    assert plan.emit_command(["t"], ["c"]) == {"eye": ("t", "c")}
    with pytest.raises(StopIteration):
        plan.emit_command(["t"], ["c"])


def test_run_without_a_command_warns():
    def nothing(d, b):
        return
        yield
    plan = MotorPlan("idle", nothing)
    with pytest.warns(RuntimeWarning, match="nothing ended without emitting a command"):
        with pytest.raises(StopIteration):
            plan.emit_command(["t"], ["c"])


def test_multi_step_generator_receives_each_cycle():
    def two_steps(d, b):
        d, b = yield {"step": 1, "seen": d[0]}
        yield {"step": 2, "seen": d[0]}
    plan = MotorPlan("two", two_steps)
    assert plan.emit_command(["a"]) == {"step": 1, "seen": "a"}
    assert plan.emit_command(["b"]) == {"step": 2, "seen": "b"}


def test_execution_removes_ended_plan_and_restarts_it_when_reselected():
    saccade = MotorPlan("saccade", one_shot)
    step = MotorPlan("step", lambda d, b: {"legs": d[0]})
    walk = MotorPlan("walk", lambda d, b: (yield from ({"legs": i} for i in range(3))))
    ex = MotorPlanExecution([])
    active = lambda: [p.name for p in ex.current_plans]  # noqa: E731

    assert ex.run(saccade, ["x"]) == {"eye": "x"} and active() == ["saccade"]
    assert ex.run(step, ["y"]) == {"legs": "y"} and active() == ["step"]      # saccade ended, removed
    assert ex.run(walk, ["w"]) == {"legs": 0} and active() == ["walk"]        # step ended, removed
    assert ex.run(walk, ["w"]) == {"legs": 1} and active() == ["walk"]        # generator keeps going
    assert ex.run(saccade, ["z"]) == {"eye": "z"} and active() == ["walk", "saccade"]
    assert ex.run(saccade, ["v"]) == {"eye": "v"}      # ended and restarted in the same cycle
    assert active() == ["saccade"]                     # walk yielded its last command, then ended
