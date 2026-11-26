"""Active-perception VQA environment and data sources.

The environment poses multiple-choice visual questions but never hands the
agent the whole image at full resolution. The agent sees only a *fovea*: the
crop of the image within the fovea's current ``bounds``, resized to ``fovea_px``,
plus a *periphery*: the whole image at low resolution (``periphery_px``).
At the start of each episode the fovea rests on ``start_bounds`` (by default
the centre half-size box). To see detail elsewhere the agent must move it.

Stimuli (returned by :meth:`VQAEnvironment.current_sensory_stimuli`)::

    {
        "done":     False,
        "episode":  int,              # index of the current question
        "question": str,
        "choices":  list[str],
        "bounds":   Box,              # the fovea's bounds, normalised (x0, y0, x1, y1)
        "fovea":    PIL.Image,        # crop within the bounds, fovea_px square
        "periphery": PIL.Image,       # whole image, periphery_px square (blurry)
        "step":     int,              # saccades made in this episode
        "feedback": dict | None,      # result of the previous episode, once
    }

After the last question the stimuli are ``{"done": True, "feedback": ...}``.

Motor commands (dicts, as produced by lidapy motor plans):

* ``{"eye": box}``    – saccade/zoom to a normalised box. ``None`` is a no-op.
* ``{"answer": str}`` – commit to an answer. The episode is scored, the next
  question is loaded, and the result (``correct``, ``ground_truth``, ...)
  arrives as ``feedback`` with the next stimuli so the agent can learn from it.

Data sources: :func:`synthetic_samples` (procedurally generated cluttered
scenes, no download needed) and :func:`load_json_samples` (your own images).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from lidapy.utils import get_logger

from gemma_vqa_agent.embedders import PALETTE, SHAPES
from gemma_vqa_agent.nodes import Box

try:
    from lidapy.agent import Environment
except ImportError:  # pragma: no cover
    # lidapy/agent.py can fail to import while it is being edited (e.g. the
    # working tree's ``from typing import dict``). This fallback has the same
    # interface, so the agent keeps working either way.
    from abc import ABC, abstractmethod

    class Environment(ABC):  # type: ignore[no-redef]
        """Minimal stand-in for :class:`lidapy.agent.Environment`."""

        def __init__(self):
            self.logger = get_logger(self.__class__.__name__)

        def execute(self, motor_commands):
            """Apply ``motor_commands`` (if any) and return the new stimuli."""
            if motor_commands:
                self.run_commands(motor_commands)
            return self.current_sensory_stimuli()

        @abstractmethod
        def run_commands(self, motor_commands):
            """Apply a motor-command dict to the world."""

        @abstractmethod
        def current_sensory_stimuli(self) -> dict[str, Any]:
            """Return what the agent currently senses."""

#: The whole image; every episode starts fixated here.
FULL_VIEW: Box = (0.0, 0.0, 1.0, 1.0)
#: Centre half-size box of the image (one of the overlapping look boxes), where the fovea starts by default.
CENTER_BOX: Box = (0.25, 0.25, 0.75, 0.75)


@dataclass
class VQASample:
    """One multiple-choice visual question.

    Attributes:
        image: The full-resolution scene.
        question: Natural-language question.
        choices: Candidate answers. The agent always answers with one of these.
        answer: Ground-truth answer (case-insensitive match), or ``None`` if unknown.
        meta: Free-form extra data (synthetic scenes store ``objects`` and ``target``).
    """
    image: Image.Image
    question: str
    choices: list[str]
    answer: str | None = None
    meta: dict = field(default_factory=dict)


def crop_box(image: Image.Image, box: Box, size: int | None = None) -> Image.Image:
    """Crop a normalised box out of an image.

    Args:
        image: Source image.
        box: Normalised ``(x0, y0, x1, y1)``. The crop is at least 1 pixel wide/high.
        size: If given, resize the crop to ``size x size`` (bicubic). Non-square
            boxes are stretched, which is fine for embedding.

    Returns:
        The cropped (and optionally resized) image.
    """
    w, h = image.size
    x0, y0, x1, y1 = box
    crop = image.crop((round(x0 * w), round(y0 * h), max(round(x1 * w), round(x0 * w) + 1),
                       max(round(y1 * h), round(y0 * h) + 1)))
    if size is not None:
        crop = crop.resize((size, size), Image.Resampling.BICUBIC)
    return crop


class VQAEnvironment(Environment):
    """Sequential multiple-choice VQA with a movable fovea.

    Episodes run in order through ``samples``. An episode ends when the agent
    sends an ``answer`` command. The environment is ``done`` after the last one.

    Args:
        samples: Questions to pose (at least one).
        fovea_px: Side length of the fovea image handed to the agent.
        periphery_px: Side length of the low-resolution whole-image periphery.
        start_bounds: The fovea's bounds when an episode starts.

    Attributes:
        results: One dict per answered question: ``index``, ``question``,
            ``answer``, ``ground_truth``, ``correct`` (``None`` without ground
            truth) and ``fixations`` (number of saccades made).
        done: ``True`` once every sample has been answered.

    Raises:
        ValueError: If ``samples`` is empty.
    """

    def __init__(self, samples: Sequence[VQASample], fovea_px: int = 384, periphery_px: int = 96,
                 start_bounds: Box = CENTER_BOX):
        super().__init__()
        self.samples = list(samples)
        if not self.samples:
            raise ValueError("VQAEnvironment needs at least one sample")
        self.fovea_px = fovea_px
        self.periphery_px = periphery_px
        self.start_bounds = tuple(start_bounds)
        self.index = 0
        self.bounds: Box = self.start_bounds
        self.step_in_episode = 0
        self.feedback: dict | None = None
        self.results: list[dict] = []
        self.done = False
        self._load(0)

    # -- episode management -------------------------------------------------
    def _load(self, index):
        """Start episode ``index`` with the fovea back on ``start_bounds``."""
        self.index = index
        self.bounds = self.start_bounds
        self.step_in_episode = 0

    @property
    def current(self) -> VQASample:
        """The sample of the current episode."""
        return self.samples[self.index]

    # -- Environment interface ---------------------------------------------
    def run_commands(self, motor_commands):
        """Apply one motor-command dict.

        ``answer`` takes precedence over ``eye`` if both are present. Commands
        are ignored once the environment is done.

        Args:
            motor_commands: ``{"eye": box}`` or ``{"answer": str}``.
        """
        if self.done:
            return
        if motor_commands.get("answer") is not None:
            self._answer(motor_commands["answer"])
        elif motor_commands.get("eye") is not None:
            self.bounds = tuple(float(v) for v in motor_commands["eye"])  # type: ignore
            self.step_in_episode += 1

    def _answer(self, answer):
        """Score ``answer``, queue feedback and advance to the next episode."""
        s = self.current
        correct = None if s.answer is None else answer.strip().lower() == s.answer.strip().lower()
        result = {"index": self.index, "question": s.question, "answer": answer,
                  "ground_truth": s.answer, "correct": correct, "fixations": self.step_in_episode}
        self.results.append(result)
        self.feedback = result
        self.logger.info(f"Q{self.index}: {s.question!r} -> {answer!r} (gt={s.answer!r})")
        if self.index + 1 >= len(self.samples):
            self.done = True
        else:
            self._load(self.index + 1)

    def current_sensory_stimuli(self) -> dict[str, Any]:
        """Return the stimuli dict described in the module docstring.

        Pending feedback is delivered exactly once, then cleared.
        """
        feedback, self.feedback = self.feedback, None
        if self.done:
            return {"done": True, "feedback": feedback}
        s = self.current
        return {
            "done": False,
            "episode": self.index,
            "question": s.question,
            "choices": list(s.choices),
            "bounds": self.bounds,
            "fovea": crop_box(s.image.convert("RGB"), self.bounds, self.fovea_px),
            "periphery": crop_box(s.image.convert("RGB"), FULL_VIEW, self.periphery_px),
            "step": self.step_in_episode,
            "feedback": feedback,
        }

    def accuracy(self) -> float | None:
        """Fraction answered correctly among samples with ground truth.

        Returns:
            Accuracy in ``[0, 1]``, or ``None`` if no answered sample has ground truth.
        """
        scored = [r["correct"] for r in self.results if r["correct"] is not None]
        return sum(scored) / len(scored) if scored else None


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------

def load_json_samples(path: str | Path) -> list[VQASample]:
    """Load samples from a JSON file.

    Expected format::

        [{"image": "img/cat.jpg", "question": "What animal is this?",
          "choices": ["cat", "dog"], "answer": "cat"}, ...]

    ``answer`` is optional. Relative image paths are resolved against the
    JSON file's directory.

    Args:
        path: Path to the JSON file.

    Returns:
        The loaded samples, images converted to RGB.
    """
    path = Path(path)
    rows = json.loads(path.read_text())
    samples = []
    for row in rows:
        img_path = Path(row["image"])
        if not img_path.is_absolute():
            img_path = path.parent / img_path
        samples.append(VQASample(Image.open(img_path).convert("RGB"), row["question"],
                                 list(row["choices"]), row.get("answer")))
    return samples


def _draw_shape(draw, shape, cx, cy, r, color):
    """Draw a filled circle/square/triangle centred at ``(cx, cy)`` with radius ``r``."""
    if shape == "circle":
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    elif shape == "square":
        draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=color)
    else:
        draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=color)


def synthetic_samples(n: int = 20, seed: int = 0, size: int = 512, n_objects: int = 4,
                      radius: tuple[int, int] = (14, 24)) -> list[VQASample]:
    """Generate cluttered scenes of small coloured shapes.

    The objects are small relative to the image (default radius 14-24 px on
    512 px), so a whole-image fixation is ambiguous and answering reliably
    needs fixation on the right object. That makes these scenes a controlled
    test of active perception.

    Each scene has ``n_objects`` non-overlapping shapes, each a different
    colour from :data:`~gemma_vqa_agent.embedders.PALETTE`, on a faintly
    textured background. Each scene gets one of two question types:

    * ``"What color is the <shape>?"``, asked only if that shape is unique in
      the scene. Four colour choices: the answer plus three random distractors.
    * ``"What shape is the <color> object?"``, with choices circle/square/triangle.

    Args:
        n: Number of samples.
        seed: RNG seed; the same seed always gives the same samples.
        size: Image side length in pixels.
        n_objects: Shapes per scene (at most ``len(PALETTE)``).
        radius: Inclusive ``(min, max)`` shape radius in pixels.

    Returns:
        Samples whose ``meta`` holds ``objects`` (colour, shape, normalised
        centre of each object) and ``target`` (the object being asked about).
    """
    rng = random.Random(seed)
    colors = list(PALETTE)
    samples = []
    while len(samples) < n:
        img = Image.new("RGB", (size, size), (245, 245, 240))
        draw = ImageDraw.Draw(img)
        # faint grey strokes so the background is not perfectly uniform
        for _ in range(60):
            x, y = rng.randrange(size), rng.randrange(size)
            g = rng.randrange(200, 235)
            draw.line((x, y, x + rng.randrange(-30, 30), y + rng.randrange(-30, 30)), fill=(g, g, g))
        obj_colors = rng.sample(colors, n_objects)
        obj_shapes = [rng.choice(SHAPES) for _ in range(n_objects)]
        placed: list[tuple[int, int, int]] = []
        for color, shape in zip(obj_colors, obj_shapes):
            for _ in range(200):  # rejection-sample a non-overlapping position
                r = rng.randint(*radius)
                cx, cy = rng.randint(r + 4, size - r - 4), rng.randint(r + 4, size - r - 4)
                if all((cx - px) ** 2 + (cy - py) ** 2 > (r + pr + 20) ** 2 for px, py, pr in placed):
                    placed.append((cx, cy, r))
                    _draw_shape(draw, shape, cx, cy, r, PALETTE[color])
                    break
        objects = [{"color": c, "shape": s, "center": (p[0] / size, p[1] / size)}
                   for c, s, p in zip(obj_colors, obj_shapes, placed)]
        unique_shapes = [o for o in objects if obj_shapes.count(o["shape"]) == 1]
        if unique_shapes and rng.random() < 0.5:
            target = rng.choice(unique_shapes)
            question = f"What color is the {target['shape']}?"
            distractors = rng.sample([c for c in colors if c != target["color"]], 3)
            choices: list[str] = distractors + [target["color"]]
            answer = target["color"]
        else:
            target = rng.choice(objects)
            question = f"What shape is the {target['color']} object?"
            choices = [str(s) for s in SHAPES]
            answer = target["shape"]
        rng.shuffle(choices)
        samples.append(VQASample(img, question, choices, answer,
                                 meta={"objects": objects, "target": target}))
    return samples
