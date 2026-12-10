"""Procedurally generated cluttered scenes of small coloured shapes (no download needed).

The colour and shape vocabulary (:data:`~gemma_vqa_agent.core.embedders.PALETTE`,
:data:`~gemma_vqa_agent.core.embedders.SHAPES`) lives with the toy embedder,
which is aligned to it.
"""
from __future__ import annotations

import random

from PIL import Image, ImageDraw

from gemma_vqa_agent.core.embedders import PALETTE, SHAPES
from gemma_vqa_agent.core.environment import VQASample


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
    colour from :data:`~gemma_vqa_agent.core.embedders.PALETTE`, on a faintly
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
