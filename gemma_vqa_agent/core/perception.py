"""Perception for the EmbeddingGemma 2 VQA agent.

:class:`ActivePerception` holds the episode's perceptual state and provides two
outputs.

**Ventral path:** sensory-memory feature detectors whose nodes enter the CSM.

* ``detect_question``   – the question node (once per episode)
* ``detect_hypotheses`` – one hypothesis node per choice (once per episode)
* ``detect_periphery`` – whole-image, low-resolution context node (once per episode)
* ``detect_fovea``     – a fixation node whenever the eye moves (revisits included)

**Dorsal path:** dorsal feature detectors whose nodes are the saccade targets.
The sensory system stores them as its ``dorsal_update`` and the sensory motor
system hands them to motor plans. They never enter the CSM, as in LIDA's dorsal
stream.

* ``detect_look_targets`` – look targets (computed once per episode)
* ``detect_zoom_targets`` – zoom targets (recomputed whenever the eye moves)

* *look* targets: ``grid × grid`` overlapping half-size boxes of the whole
  scene, previewed from the **low-resolution periphery** (once per episode).
  Together with the whole-image periphery node, this is the agent's peripheral
  vision.
* *zoom* targets: ``grid × grid`` overlapping half-size boxes within the fovea's
  current bounds (only if they are at least ``min_box`` wide), previewed from the
  **high-resolution fovea** (recomputed whenever the eye moves).

With ``grid=3`` the boxes sit at offsets 0, 1/4 and 1/2 of their parent along each
axis: the four quadrants plus the windows that straddle their borders, so an
object on a border is always fully inside some box. The fovea starts on the
centre half-size box. ``look`` lands at half-image scale, and with
``min_box=0.12`` ``zoom`` goes down to 1/4 and then 1/8 of the image.

Perception computes **no answer evidence**. Answers are built in the CSM by
internal actions that procedural memory selects (see :mod:`gemma_vqa_agent.core.actions`).
"""
from __future__ import annotations

import numpy as np

from lidapy.utils import get_logger

from gemma_vqa_agent.core.embedders import Embedder
from gemma_vqa_agent.core.environment import FULL_VIEW, crop_box
from gemma_vqa_agent.core.nodes import (Box, FixationNode, HypothesisNode, PeripheryNode,
                                   QuestionNode, RegionNode)

logger = get_logger(__name__)

#: How a (question, choice) pair is turned into hypothesis text for embedding.
DEFAULT_HYPOTHESIS_TEMPLATE = "{question} Answer: {choice}"


def child_boxes(box: Box, grid: int = 3, scale: float = 0.5) -> list[Box]:
    """Propose overlapping sub-windows of a box.

    With the defaults, this gives 9 half-size windows at offsets 0, 1/4 and 1/2
    of the parent along each axis (the quadrants plus windows that straddle
    their borders).

    Args:
        box: Parent box (normalised).
        grid: Windows per axis (``grid**2`` total).
        scale: Child side length as a fraction of the parent's.

    Returns:
        Child boxes in row-major order, rounded to 6 decimals so they compare
        equal to the bounds the environment echoes back.
    """
    x0, y0, x1, y1 = box
    w, h = (x1 - x0) * scale, (y1 - y0) * scale
    steps = np.linspace(0.0, 1.0 - scale, grid)
    return [(round(x0 + sx * (x1 - x0), 6), round(y0 + sy * (y1 - y0), 6),
             round(x0 + sx * (x1 - x0) + w, 6), round(y0 + sy * (y1 - y0) + h, 6))
            for sy in steps for sx in steps]


def relative_box(inner: Box, outer: Box) -> Box:
    """Express ``inner`` in the normalised coordinates of ``outer`` (to crop it from an image of ``outer``)."""
    ox0, oy0, ox1, oy1 = outer
    ow, oh = ox1 - ox0, oy1 - oy0
    return ((inner[0] - ox0) / ow, (inner[1] - oy0) / oh, (inner[2] - ox0) / ow, (inner[3] - oy0) / oh)


def _fmt(box: Box) -> str:
    """Compact text form of a box for node contents and logs."""
    return "(" + ",".join(f"{v:.2f}" for v in box) + ")"


class ActivePerception:
    """Episode-level perceptual state, the ventral feature detectors and the dorsal saccade targets.

    Register the question sensor before the eye sensors: the target previews need the
    question embedding (their activation is question relevance).

    Args:
        embedder: Joint text/image embedder.
        hypothesis_template: Format string with ``{question}`` and ``{choice}``.
        grid: Look / zoom boxes per axis (overlapping, half the parent's size).
        min_box: Smallest zoom box (fraction of the image width); bounds zoom depth.
        thumb_px: Side length of the target previews that get embedded.

    Attributes:
        question_emb: The current question's embedding (``None`` before the first cycle).
        hypotheses: The episode's :class:`HypothesisNode` per choice (empty before the first cycle).
        bounds: The fovea's current bounds (``None`` before the first cycle).
        periphery: The episode's :class:`PeripheryNode` (``None`` before the first cycle).
        look_targets: Half-size boxes of the scene (``RegionNode``, ``source="periphery"``).
        zoom_targets: Half-size boxes within the current bounds (``RegionNode``, ``source="fovea"``).
        zoom_bounds: The bounds :attr:`zoom_targets` were computed for.
        cycle: Perception cycles this episode.
    """

    def __init__(self, embedder: Embedder, hypothesis_template: str = DEFAULT_HYPOTHESIS_TEMPLATE,
                 grid: int = 3, min_box: float = 0.12, thumb_px: int = 224):
        self.embedder = embedder
        self.hypothesis_template = hypothesis_template
        self.grid = grid
        self.min_box = min_box
        self.thumb_px = thumb_px
        self.reset()

    def reset(self):
        """Forget all episode state (called when a new episode starts)."""
        self.question: str | None = None
        self.question_emb: np.ndarray | None = None
        self.hypotheses: list[HypothesisNode] = []
        self.bounds: Box | None = None
        self.periphery: PeripheryNode | None = None
        self.look_targets: list[RegionNode] = []
        self.zoom_targets: list[RegionNode] = []
        self.zoom_bounds: Box | None = None
        self.cycle = 0

    def _targets(self, image, boxes, frame: Box, source: str) -> list[RegionNode]:
        """Embed previews of ``boxes`` cropped from ``image`` (which shows ``frame``)."""
        if not boxes:
            return []
        thumbs = [crop_box(image, relative_box(b, frame), self.thumb_px) for b in boxes]
        embs = self.embedder.embed_images(thumbs)
        return [RegionNode(f"{source}@{_fmt(b)}", max(0.0, float(e @ self.question_emb)), features=e, box=b, source=source)
                for b, e in zip(boxes, embs)]

    # -- ventral feature detectors -------------------------------------------------
    def detect_question(self, stimuli):
        """The question node on the episode's first cycle, else ``None``.

        ``base_activation=1`` keeps it in the decaying CSM for the whole episode.
        """
        if stimuli.get("done") or self.question is not None:
            return None
        self.question = stimuli["question"]
        self.question_emb = self.embedder.embed_text(self.question, kind="query")
        return QuestionNode(self.question, 1.0, features=self.question_emb, base_activation=1.0)

    def detect_hypotheses(self, stimuli):
        """One hypothesis node per answer choice on the episode's first cycle, else ``None``.

        Each is the question with that choice filled in (``hypothesis_template``).
        ``base_activation=1`` keeps them in the decaying CSM for the whole episode.
        """
        if stimuli.get("done") or self.hypotheses:
            return None
        texts = [self.hypothesis_template.format(question=stimuli["question"], choice=c)
                 for c in stimuli["choices"]]
        hyps = self.embedder.embed_texts(texts, kind="query")
        self.hypotheses = [HypothesisNode(f"hypothesis:{c}", 1.0, features=h, base_activation=1.0, answer=c)
                           for c, h in zip(stimuli["choices"], hyps)]
        return self.hypotheses

    def detect_periphery(self, stimuli):
        """The whole-scene periphery node, on the episode's first cycle, else ``None``."""
        if stimuli.get("done") or self.periphery is not None:
            return None
        emb = self.embedder.embed_image(stimuli["periphery"])
        self.periphery = PeripheryNode("periphery", 1.0, features=emb, base_activation=1.0)
        return self.periphery

    def detect_fovea(self, stimuli):
        """A :class:`FixationNode` whenever the eye moves, else ``None``.

        Returning to an earlier location counts as a change: looking again gives
        a fresh fixation. It also advances :attr:`cycle`.
        """
        if stimuli.get("done"):
            return None
        self.cycle += 1
        box = tuple(stimuli["bounds"])
        if box == self.bounds:
            return None
        self.bounds = box
        emb = self.embedder.embed_image(stimuli["fovea"])
        return FixationNode(f"fixation@{_fmt(box)}", 1.0, features=emb, box=box, cycle=self.cycle)

    # -- dorsal feature detectors ----------------------------------------------------
    def detect_look_targets(self, stimuli):
        """Look targets: half-size boxes of the scene, previewed from the periphery (computed once per episode)."""
        if stimuli.get("done"):
            return None
        if not self.look_targets:
            self.look_targets = self._targets(stimuli["periphery"], child_boxes(FULL_VIEW, self.grid),
                                              FULL_VIEW, "periphery")
        return self.look_targets

    def detect_zoom_targets(self, stimuli):
        """Zoom targets: half-size boxes within the fovea's bounds, previewed from the fovea.

        Recomputed whenever the bounds change; empty once the boxes would be
        narrower than ``min_box``.
        """
        if stimuli.get("done"):
            return None
        box = tuple(stimuli["bounds"])
        if box != self.zoom_bounds:
            self.zoom_bounds = box
            kids = [b for b in child_boxes(box, self.grid) if (b[2] - b[0]) >= self.min_box - 1e-9]
            self.zoom_targets = self._targets(stimuli["fovea"], kids, box, "fovea")
        return self.zoom_targets
