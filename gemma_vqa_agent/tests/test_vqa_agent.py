"""Offline tests for the EmbeddingGemma 2 VQA agent (toy embedder).

These check the mechanics: perception, cue-directed actions, the answer being
built in the CSM and reported only once conscious, and the LIDA procedural pipeline
(procedural memory → action selection → behavior → sensory motor system).
Set RUN_OLLAMA=1 to also run a small training run with the real model
(``embeddinggemma-2:740m`` on a local Ollama server).
"""
import os
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lidapy.internal_actions import is_internal  # noqa: E402
from lidapy.ps import Behavior, SchemeUnit  # noqa: E402

from gemma_vqa_agent.core.actions import strongest_answer  # noqa: E402
from gemma_vqa_agent.core.agent import VQAConfig, VQALidaAgent  # noqa: E402
from gemma_vqa_agent.core.embedders import PALETTE, ToyEmbedder  # noqa: E402
from gemma_vqa_agent.core.environment import CENTER_BOX, FULL_VIEW, VQAEnvironment, VQASample  # noqa: E402
from gemma_vqa_agent.data.synthetic import synthetic_samples  # noqa: E402
from gemma_vqa_agent.core.nodes import AnswerNode, FixationNode, HypothesisNode, QuestionNode  # noqa: E402
from gemma_vqa_agent.core.perception import child_boxes  # noqa: E402


def two_object_scene():
    """Red square top-left, blue circle bottom-right."""
    img = Image.new("RGB", (256, 256), (245, 245, 240))
    d = ImageDraw.Draw(img)
    d.rectangle((30, 30, 70, 70), fill=PALETTE["red"])
    d.ellipse((180, 180, 220, 220), fill=PALETTE["blue"])
    return img


BLUE_Q = VQASample(two_object_scene(), "What shape is the blue object?",
                   ["circle", "square", "triangle"], "circle")
BLUE_BOX = child_boxes(FULL_VIEW)[8]      # bottom-right half-size look box, contains the blue circle


def on_circle():
    """An environment whose fovea starts on the look box that contains the blue circle."""
    return VQAEnvironment([BLUE_Q], start_bounds=BLUE_BOX)


def perceive(agent, env, commands=None):
    """Run perception + CSM for one environment step; returns the stimuli."""
    stimuli = env.execute(commands)
    if stimuli["episode"] != agent.episode:
        agent._start_episode(stimuli["episode"])
    agent.csm.run(agent.sensory_system.process(stimuli))
    return stimuli


def scheme(agent, name):
    """The agent's innate scheme whose action has the given name."""
    return next(s for s in agent.procedural_system.pm.schemes
                if isinstance(s, SchemeUnit) and s.action.name == name)


def action(agent, name):
    """The agent's action object with the given name."""
    return scheme(agent, name).action


def test_boxes_are_overlapping_halves():
    """9 half-size boxes: the quadrants plus border-straddling ones; the centre box is where the fovea starts."""
    boxes = child_boxes(FULL_VIEW)
    assert len(boxes) == 9 and (0.0, 0.0, 0.5, 0.5) in boxes and boxes[4] == CENTER_BOX
    assert sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes) > 1.0          # they overlap
    assert all(abs((b[2] - b[0]) - 0.25) < 1e-6 for b in child_boxes(boxes[0]))


def test_environment_provides_periphery_and_feedback():
    """Stimuli include fovea and periphery; answering scores and delivers feedback once."""
    env = VQAEnvironment([BLUE_Q], fovea_px=64, periphery_px=32)
    s = env.execute(None)
    assert s["fovea"].size == (64, 64) and s["periphery"].size == (32, 32)
    s = env.execute({"answer": "circle"})
    assert s["done"] and s["feedback"]["correct"] is True


def test_perception_fills_csm_and_dorsal_stream():
    """Question, hypotheses, periphery and fixation go to the CSM; look/zoom targets only to the dorsal stream."""
    agent = VQALidaAgent(ToyEmbedder())
    perceive(agent, VQAEnvironment([BLUE_Q]))
    kinds = {n.kind for n in agent.csm.get_all_nodes()}
    assert kinds == {"question", "hypothesis", "periphery", "fixation"}
    assert len([n for n in agent.csm.get_all_nodes() if isinstance(n, HypothesisNode)]) == 3
    sources = [r.source for r in agent.sensory_system.dorsal_update]
    assert sources.count("periphery") == 9 and sources.count("fovea") == 9


def test_revisiting_a_place_gives_a_fresh_fixation():
    """Only moving the eye gives a new percept, and returning to earlier bounds counts as a move."""
    agent = VQALidaAgent(ToyEmbedder())
    env = VQAEnvironment([BLUE_Q])
    perceive(agent, env)                                    # fovea starts on the centre box
    perceive(agent, env)                                    # same bounds: nothing new
    perceive(agent, env, {"eye": BLUE_BOX})
    perceive(agent, env, {"eye": CENTER_BOX})               # back to the centre box
    assert len([n for n in agent.csm.get_all_nodes() if isinstance(n, FixationNode)]) == 3


def test_zoom_goes_two_levels_below_a_look_box():
    """From a 1/2 look box, zoom reaches 1/4 then 1/8 of the image; below min_box zoom is a no-op, look still works."""
    agent = VQALidaAgent(ToyEmbedder())
    env = on_circle()
    perceive(agent, env)
    zooms = lambda: [r.box for r in agent.sensory_system.dorsal_update if r.source == "fovea"]  # noqa: E731
    assert zooms() == child_boxes(BLUE_BOX)
    perceive(agent, env, {"eye": zooms()[4]})                 # 1/4 of the image
    assert all(abs((b[2] - b[0]) - 0.125) < 1e-6 for b in zooms())
    perceive(agent, env, {"eye": zooms()[4]})                 # 1/8: the deepest level
    assert zooms() == []
    dorsal, broadcast = agent.sensory_system.dorsal_update, agent.csm.get_all_nodes()
    assert action(agent, "zoom:question").emit_command(dorsal, broadcast) == {"eye": None}
    assert action(agent, "look:question").emit_command(dorsal, broadcast)["eye"] is not None


def test_support_builds_answer_structure_in_csm():
    """support:fixation creates and then strengthens the AnswerNode of the matching hypothesis."""
    agent = VQALidaAgent(ToyEmbedder())
    perceive(agent, on_circle())
    support = action(agent, "support:fixation")
    assert is_internal(support)
    support.execute(agent.csm, agent.csm.get_all_nodes())
    first = strongest_answer(agent.csm.get_all_nodes())
    assert isinstance(first, AnswerNode) and first.answer == "circle" and first.activation > 0
    a0 = first.activation
    support.execute(agent.csm, agent.csm.get_all_nodes())
    assert strongest_answer(agent.csm.get_all_nodes()) is first and first.activation > a0


def test_answer_is_reported_only_once_conscious():
    """A weak AnswerNode loses to the perceptual coalitions; a strong one is broadcast and reported."""
    agent = VQALidaAgent(ToyEmbedder(), VQAConfig(deliberation_level=0.6))
    perceive(agent, VQAEnvironment([BLUE_Q]))
    hyp = next(n for n in agent.csm.get_all_nodes() if isinstance(n, HypothesisNode) and n.answer == "square")
    weak = AnswerNode("answer:square", 0.3, features=hyp.features, answer="square")
    agent.csm.add_node(weak)
    winner = agent.gw.run(agent.csm)
    assert not any(isinstance(n, AnswerNode) for n in winner.get_nodes())

    weak.activation = 0.95
    agent.gw.reset()
    winner = agent.gw.run(agent.csm)
    assert weak in winner.get_nodes()
    behavior = agent.procedural_system.selected_behavior        # selected on receiving the broadcast
    act = behavior.find_action(winner)
    assert act.name == "report"
    assert act.emit_command([], winner.get_nodes()) == {"answer": "square"}


@pytest.mark.parametrize("name, start", [("look:question", CENTER_BOX), ("zoom:question", BLUE_BOX)])
def test_eye_movement_lands_on_cued_region(name, start):
    """look (from the centre) and zoom (inside the circle's look box) fixate a box overlapping the blue circle."""
    agent = VQALidaAgent(ToyEmbedder())
    perceive(agent, VQAEnvironment([BLUE_Q], start_bounds=start))
    cmd = action(agent, name).emit_command(agent.sensory_system.dorsal_update, agent.csm.get_all_nodes())
    x0, y0, x1, y1 = cmd["eye"]
    blue, red = (180 / 256, 220 / 256), (30 / 256, 70 / 256)
    assert x0 < blue[1] and x1 > blue[0] and y0 < blue[1] and y1 > blue[0]
    assert x0 > red[1] or y0 > red[1]


def test_broadcast_reaches_motor_plans_through_sensory_motor_system():
    """The GW broadcast is delivered to the SMS; a saccade uses it to filter dorsal targets, and needs it."""
    agent = VQALidaAgent(ToyEmbedder())
    perceive(agent, VQAEnvironment([BLUE_Q], start_bounds=CENTER_BOX))
    sms = agent.sensory_motor_system
    dorsal = agent.sensory_system.dorsal_update
    winner = agent.gw.run(agent.csm)
    assert sms.broadcast == winner.get_nodes()                   # the GW delivered the broadcast
    behavior = Behavior(scheme(agent, "look:question"), winner)

    def run():
        sms.run(selected_behavior=behavior, dorsal_update=dorsal, winning_coalition=winner)
        return sms.get_motor_commands()

    sms.broadcast = []
    assert run() == {"eye": None}                                # no broadcast, no cue: no saccade
    sms.receive_broadcast(winner)
    cues = [n.features for n in winner.get_nodes() if isinstance(n, QuestionNode)]
    looks = [r for r in dorsal if r.source == "periphery"]
    expected = max(looks, key=lambda r: max(float(c @ r.features) for c in cues)).box if cues else None
    assert run() == {"eye": expected}


def test_situation_composes_conscious_fixations():
    """support:situation uses the fixations that were conscious this episode."""
    agent = VQALidaAgent(ToyEmbedder())
    perceive(agent, on_circle())
    assert agent.gw.run(agent.csm).attention_codelet.name == "scene"
    coalition = agent.gw.run(agent.csm)          # scene is refractory: the fixation gets its turn
    assert any(isinstance(n, FixationNode) for n in coalition.get_nodes())
    assert len(agent.conscious.fixations()) == 1
    action(agent, "support:situation").execute(agent.csm, coalition.get_nodes())
    assert strongest_answer(agent.csm.get_all_nodes()).answer == "circle"


def test_internal_actions_send_no_motor_command():
    """A cycle that runs an internal action returns no environment command."""
    agent = VQALidaAgent(ToyEmbedder())
    agent.procedural_system.run = lambda coalition: Behavior(scheme(agent, "support:fixation"), coalition)
    assert agent.step(VQAEnvironment([BLUE_Q]).execute(None)) is None


def test_run_answers_within_the_cap_and_keeps_procedural_memory_fixed():
    """Every question is answered within the cycle cap, and the innate schemes neither grow nor decay."""
    agent = VQALidaAgent(ToyEmbedder(min_blob_fraction=0.02))
    innate = list(agent.procedural_system.pm.schemes)
    base = [s.base_activation for s in innate]
    results = agent.run(VQAEnvironment(synthetic_samples(15, seed=3)))
    cap = agent.config.max_cycles_per_episode
    assert len(results) == 15
    assert all(len([t for t in agent.trace if t["episode"] == r["index"]]) <= cap for r in results)
    assert agent.procedural_system.pm.schemes == innate
    assert [s.base_activation for s in innate] == base


def test_timeouts_report_a_fallback_answer():
    """An episode that hits the cycle cap still answers."""
    agent = VQALidaAgent(ToyEmbedder(), VQAConfig(max_cycles_per_episode=1))
    results = agent.run(VQAEnvironment([BLUE_Q, BLUE_Q]))
    assert len(results) == 2 and all(r["answer"] in BLUE_Q.choices for r in results)
    assert len(agent.trace) == 2


def test_cycle_goes_through_the_procedural_pipeline():
    """A motor plan's behavior is selected by the procedural system and run by the sensory motor system."""
    agent = VQALidaAgent(ToyEmbedder())
    selected, ran = [], []
    ps_run, sms_run = agent.procedural_system.run, agent.sensory_motor_system.run
    agent.procedural_system.run = lambda coalition: selected.append(ps_run(coalition)) or selected[-1]
    agent.sensory_motor_system.run = lambda **kw: ran.append(kw["selected_behavior"]) or sms_run(**kw)
    env = VQAEnvironment([BLUE_Q])
    commands, stimuli = None, None
    for _ in range(agent.config.max_cycles_per_episode):
        stimuli = env.execute(commands)
        if stimuli.get("done"):
            break
        commands = agent.step(stimuli)
    assert selected and all(isinstance(b, Behavior) for b in selected)
    assert ran and all(b in selected for b in ran)
    assert all(not is_internal(b.scheme.action_stream[0].action) for b in ran)


@pytest.mark.skipif(os.environ.get("RUN_OLLAMA") != "1",
                    reason="set RUN_OLLAMA=1 to run with embeddinggemma-2 on a local Ollama server")
def test_ollama_smoke():
    """With the real model, a short run completes."""
    from gemma_vqa_agent.core.embedders import OllamaEmbedder

    agent = VQALidaAgent(OllamaEmbedder())
    assert len(agent.run(VQAEnvironment(synthetic_samples(3, seed=2)))) == 3


def test_support_passes_cue_activation():
    """A faded fixation gives proportionally less support than a fresh one."""
    agent = VQALidaAgent(ToyEmbedder())
    perceive(agent, on_circle())
    fixation = next(n for n in agent.csm.get_all_nodes() if isinstance(n, FixationNode))
    support = action(agent, "support:fixation")
    fixation.activation = 1.0
    support.execute(agent.csm, [fixation])
    fresh = strongest_answer(agent.csm.get_all_nodes()).activation
    answer = strongest_answer(agent.csm.get_all_nodes())
    answer.activation = 0.0
    fixation.activation = 0.5
    support.execute(agent.csm, [fixation])
    assert abs(answer.activation - fresh / 2) < 1e-6


def test_support_uses_only_conscious_cues():
    """Without the periphery in the broadcast, support:periphery does nothing."""
    agent = VQALidaAgent(ToyEmbedder())
    perceive(agent, VQAEnvironment([BLUE_Q]))
    action(agent, "support:periphery").execute(agent.csm, [])
    assert strongest_answer(agent.csm.get_all_nodes()) is None


def test_debug_session_records_a_cycle():
    """The debug viewer's session runs real agent cycles and records their internals."""
    from gemma_vqa_agent.viz.debug_viewer import DebugSession, describe

    session = DebugSession(VQALidaAgent(ToyEmbedder()), VQAEnvironment([BLUE_Q, BLUE_Q]))
    rec = session.step()
    assert rec["cycle"] == 1 and rec["bounds"] == CENTER_BOX
    assert {c["name"] for c in rec["codelets"]} == {"scene", "fixation", "integration", "hypothesis", "answer"}
    assert rec["winner"][0] in {"scene", "fixation"} and "selection" in rec and rec["targets"]
    assert "ATTENTION CODELETS" in describe(rec)
    while session.step() is not None:
        pass
    assert len(session.env.results) == 2


def test_latest_fixation_is_the_most_active():
    """The newest fixation node is found by activation: older ones have decayed in the CSM."""
    from gemma_vqa_agent.core.actions import latest_fixation

    agent = VQALidaAgent(ToyEmbedder())
    env = VQAEnvironment([BLUE_Q])
    perceive(agent, env)
    perceive(agent, env, {"eye": BLUE_BOX})
    fixations = [n for n in agent.csm.get_all_nodes() if isinstance(n, FixationNode)]
    newest = max(fixations, key=lambda f: f.meta["cycle"])
    assert latest_fixation(agent.csm.get_all_nodes()) is newest
    assert newest.activation > min(f.activation for f in fixations)


def test_innate_schemes_match_the_broadcast_by_type():
    """Innate schemes match by type only, and each codelet's broadcast has exactly one best innate scheme.

    In particular the integration broadcast {question, fixation, hypothesis} selects
    ``support:fixation``, not one of the saccades whose context is a subset of it.
    """
    from lidapy.global_workspace import Coalition

    agent = VQALidaAgent(ToyEmbedder())
    perceive(agent, on_circle())
    t = SchemeUnit.type_match
    codelet = agent.gw.attention_codelets[0]
    names = ["zoom:question", "zoom:hypotheses", "look:question", "look:hypotheses", "support:fixation", "report"]
    expected = {"scene": "look:question", "fixation": "zoom:question",
                "hypothesis": "zoom:hypotheses", "integration": "support:fixation"}
    for focus, best in expected.items():
        nodes = getattr(agent, f"_{focus}_focus")(agent.csm)[0]
        scores = {n: scheme(agent, n).get_context_match_score(Coalition(nodes, codelet)) for n in names}
        assert scores[best] == pytest.approx(t), focus                     # full fit and full coverage
        assert all(s < scores[best] - 1e-9 for n, s in scores.items() if n != best), (focus, scores)
        assert scores["report"] == pytest.approx(0.0)


def test_runs_repeat_exactly():
    """Two agents with the same seed produce identical traces (the CSM keeps insertion order)."""
    def run():
        agent = VQALidaAgent(ToyEmbedder(min_blob_fraction=0.02), VQAConfig(seed=3))
        agent.run(VQAEnvironment(synthetic_samples(6, seed=1)))
        return [(t["episode"], t["bounds"], t["action"], t["commands"]) for t in agent.trace]
    first = run()
    for _ in range(3):
        junk = [object() for _ in range(1000)]  # shift memory addresses between runs  # noqa: F841
        assert run() == first


def test_embedding_cache_is_transparent_and_persistent(tmp_path):
    """A cached embedder gives the same vectors, the same agent trace, and serves a rerun from disk."""
    from gemma_vqa_agent.core.embedders import CachedEmbedder

    def run(embedder):
        agent = VQALidaAgent(embedder, VQAConfig(seed=3))
        agent.run(VQAEnvironment(synthetic_samples(4, seed=1)))
        return [(t["episode"], t["bounds"], t["action"], t["commands"]) for t in agent.trace]

    plain = run(ToyEmbedder(min_blob_fraction=0.02))
    first = CachedEmbedder(ToyEmbedder(min_blob_fraction=0.02), tmp_path)
    assert run(first) == plain and first.misses > 0
    assert first.default_temperature == ToyEmbedder.default_temperature
    first.close()

    second = CachedEmbedder(ToyEmbedder(min_blob_fraction=0.02), tmp_path)  # fresh process, same file
    assert run(second) == plain
    assert second.misses == 0 and second.hits > 0
    second.close()


def test_embedding_cache_keys_on_content_and_fingerprint(tmp_path):
    """Same pixels hit (wherever they came from); other pixels or another fingerprint miss."""
    from gemma_vqa_agent.core.embedders import CachedEmbedder
    emb = CachedEmbedder(ToyEmbedder(), tmp_path)
    img = two_object_scene()
    v = emb.embed_image(img)
    assert emb.embed_image(img.copy()).tolist() == v.tolist() and (emb.hits, emb.misses) == (1, 1)
    emb.embed_images([img.crop((0, 0, 128, 128)), img.crop((0, 0, 128, 128))])  # deduped in a batch
    assert emb.misses == 2
    other = CachedEmbedder(ToyEmbedder(min_blob_fraction=0.02), tmp_path)
    assert other.path != emb.path
    other.embed_image(img)
    assert other.misses == 1


def test_embedding_cache_segments_survive_a_torn_write(tmp_path):
    """Each writer appends to its own segment; a partial last record is ignored on reload."""
    from gemma_vqa_agent.core.embedders import CachedEmbedder
    img = two_object_scene()
    a = CachedEmbedder(ToyEmbedder(), tmp_path)
    v = a.embed_image(img)
    a.close()
    b = CachedEmbedder(ToyEmbedder(), tmp_path)
    b.embed_image(img.crop((0, 0, 128, 128)))                 # a second writer, a second segment
    b.close()
    segments = sorted(b.path.glob("*.bin"))
    assert len(segments) == 2
    with open(segments[-1], "ab") as f:
        f.write(b"\x00" * 17)                                  # simulate a crash mid-record
    c = CachedEmbedder(ToyEmbedder(), tmp_path)
    assert len(c) == 2
    assert c.embed_image(img).tolist() == v.tolist() and c.misses == 0
