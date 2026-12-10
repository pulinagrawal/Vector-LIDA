"""Tests for lidapy.ss: per-sensor ventral and dorsal feature detectors."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lidapy.sensors import Sensor  # noqa: E402
from lidapy.ss import SensoryMemory, SensorySystem  # noqa: E402
from lidapy.utils import Node  # noqa: E402


def test_detectors_receive_the_full_stimuli():
    seen = []
    eye = Sensor("eye", ventral=[lambda s: seen.append(("ventral", s))],
                 dorsal=[lambda s: seen.append(("dorsal", s))])
    stimuli = {"fovea": "pixels", "question": "what?"}
    SensoryMemory([eye]).process(stimuli)
    assert seen == [("ventral", stimuli), ("dorsal", stimuli)]


def test_streams_are_kept_apart():
    what, where = Node("what", 1.0), Node("where", 0.5)
    memory = SensoryMemory([Sensor("eye", ventral=[lambda r: what], dorsal=[lambda r: [where]])])
    assert memory.process({"eye": 1}) == ([what], [where])


def test_sensors_run_in_list_order():
    order = []
    memory = SensoryMemory([Sensor("ear", ventral=[lambda r: order.append("ear")]),
                            Sensor("eye", ventral=[lambda r: order.append("eye")])])
    memory.process({"eye": 1, "ear": 1})
    assert order == ["ear", "eye"]


def test_duplicate_sensor_names_are_rejected():
    with pytest.raises(ValueError):
        SensoryMemory([Sensor("eye"), Sensor("eye")])


def test_sensory_system_returns_ventral_and_stores_dorsal_update():
    what, where = Node("what", 1.0), Node("where", 0.5)
    system = SensorySystem(sensory_memory=SensoryMemory(
        [Sensor("eye", ventral=[lambda r: what], dorsal=[lambda r: where])]))
    assert system.dorsal_update == []
    assert system.process({"eye": 1}) == [what]
    assert system.dorsal_update == [where]
    system.sensory_memory.sensors["eye"].dorsal.clear()
    system.process({"eye": 1})              # the next cycle replaces the dorsal update
    assert system.dorsal_update == []
