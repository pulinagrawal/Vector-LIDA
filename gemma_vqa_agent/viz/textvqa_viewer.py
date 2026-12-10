"""Browse TextVQA samples: image, question, human answers, OCR tokens.

Loads TextVQA from the Hugging Face Hub (``lmms-lab/textvqa``) in *streaming*
mode, so only the samples you look at are downloaded. Each frame shows:

* **the image** with its id and size;
* **the question** and the **10 human answers** as a bar chart. Each bar is
  labelled with the answer's VQA accuracy, ``min(count / 3, 1)``: the score a
  model would get for predicting that answer;
* **the OCR tokens** provided with the dataset. Tokens that appear in the
  majority answer are highlighted, so you can see at a glance whether the
  answer can be read off the OCR;
* **the image classes** (Open Images labels) and the Flickr URL.

Usage, from the repository root::

    python -m gemma_vqa_agent.viz.textvqa_viewer                         # validation, from sample 0
    python -m gemma_vqa_agent.viz.textvqa_viewer --split train --start 500
    python -m gemma_vqa_agent.viz.textvqa_viewer --grep "brand"          # only questions containing "brand"
    python -m gemma_vqa_agent.viz.textvqa_viewer --grid 12               # 12 thumbnails per page
    python -m gemma_vqa_agent.viz.textvqa_viewer -n 20 --save-dir out/ --no-show   # PNG per sample

Keys (interactive window):

==========  ====================================================
→ / space   next sample (or page, in grid mode)
←           previous sample / page
s           save the current frame as a PNG
p           print the current sample(s) to the terminal
q           quit
==========  ====================================================

Note: the ``test`` split has no answers; the answer panel is then empty.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import textwrap
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

DATASET = "lmms-lab/textvqa"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def vqa_accuracy(answer: str, answers: list[str]) -> float:
    """Standard VQA accuracy of ``answer`` against the human ``answers``.

    An answer counts as fully correct if at least 3 of the annotators gave it.
    (The official metric also averages over leave-one-out subsets of the 10
    annotators; this simpler form is what is usually reported per sample.)
    """
    a = answer.strip().lower()
    return min(sum(x.strip().lower() == a for x in answers) / 3, 1.0)


def iter_samples(split: str, grep: str | None = None, shuffle: bool = False,
                 seed: int = 0) -> Iterator[dict[str, Any]]:
    """Stream TextVQA samples from the Hub.

    Args:
        split: ``train``, ``validation`` or ``test``.
        grep: If given, keep only samples whose question contains it (case-insensitive).
        shuffle: Shuffle with a buffer of 1000 samples (streaming can't shuffle globally).
        seed: Shuffle seed.

    Yields:
        Raw dataset rows (``image`` is a PIL image).
    """
    from datasets import load_dataset  # imported lazily: it is slow to import

    ds = load_dataset(DATASET, split=split, streaming=True)
    if shuffle:
        ds = ds.shuffle(seed=seed, buffer_size=1000)
    for row in ds:
        if grep is None or grep.lower() in row["question"].lower():
            yield row


class SampleCache:
    """Random access over a stream: keeps every sample fetched so far.

    Lets the viewer step backwards without re-downloading.
    """

    def __init__(self, stream: Iterator[dict[str, Any]], start: int = 0):
        self.stream = stream
        self.items: list[dict[str, Any]] = []
        # skip the first `start` samples without keeping them
        for _ in itertools.islice(self.stream, start):
            pass
        self.offset = start
        self.exhausted = False

    def get(self, i: int) -> dict[str, Any] | None:
        """Sample ``i`` (0-based, relative to ``start``), or ``None`` past the end."""
        while len(self.items) <= i and not self.exhausted:
            try:
                self.items.append(next(self.stream))
            except StopIteration:
                self.exhausted = True
        return self.items[i] if i < len(self.items) else None


def describe(row: dict[str, Any], index: int) -> str:
    """Plain-text summary of one sample, for the terminal."""
    answers = row.get("answers") or []
    counts = Counter(a.strip().lower() for a in answers).most_common()
    return "\n".join([
        f"[{index}] image_id={row['image_id']}  question_id={row['question_id']}  "
        f"size={row['image_width']}x{row['image_height']}",
        f"  Q: {row['question']}",
        f"  answers: " + (", ".join(f"{a!r}×{c}" for a, c in counts) or "(none)"),
        f"  ocr: {' '.join(row.get('ocr_tokens') or []) or '(none)'}",
        f"  classes: {', '.join(row.get('image_classes') or [])}",
        f"  url: {row.get('flickr_original_url', '')}",
    ])


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def draw_sample(fig, row: dict[str, Any], index: int) -> None:
    """Draw the detailed single-sample view onto ``fig``."""
    fig.clear()
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1], height_ratios=[0.9, 1.4, 1.2],
                          wspace=0.08, hspace=0.45, left=0.03, right=0.97, top=0.9, bottom=0.04)
    fig.suptitle(f"#{index}   {row['question']}", fontsize=14, fontweight="bold")

    # -- image --------------------------------------------------------------
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(row["image"].convert("RGB"))
    ax.set_title(f"image_id {row['image_id']} · q {row['question_id']} · "
                 f"{row['image_width']}×{row['image_height']}", fontsize=9, color="0.35")
    ax.axis("off")

    # -- answers ------------------------------------------------------------
    answers = row.get("answers") or []
    counts = Counter(a.strip().lower() for a in answers).most_common()
    majority = counts[0][0] if counts else ""
    ax = fig.add_subplot(gs[0:2, 1])
    if counts:
        labels = [textwrap.shorten(a, 32, placeholder="…") for a, _ in counts][::-1]
        values = [c for _, c in counts][::-1]
        colors = ["#2a9d8f" if c >= 3 else "#a8c5c0" for c in values]
        bars = ax.barh(labels, values, color=colors)
        for bar, (a, c) in zip(bars, counts[::-1]):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                    f"acc {vqa_accuracy(a, answers):.2f}", va="center", fontsize=8, color="0.3")
        ax.set_xlim(0, max(values) + 1.6)
        ax.set_xlabel("annotators (of 10)   ·   dark = counts as correct (≥3)", fontsize=8)
        ax.tick_params(axis="y", labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    else:
        ax.text(0.5, 0.5, "no answers (test split)", ha="center", va="center", color="0.5")
        ax.axis("off")
    ax.set_title("human answers", fontsize=10, loc="left")

    # -- OCR tokens + metadata ---------------------------------------------
    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    ax.set_title("OCR tokens  (highlighted: in majority answer)", fontsize=10, loc="left")
    answer_words = set(majority.split())
    tokens = row.get("ocr_tokens") or []
    x, y, line_h = 0.0, 0.92, 0.12
    for tok in tokens if tokens else ["(no OCR tokens)"]:
        hit = tok.lower() in answer_words
        t = ax.text(x, y, tok, transform=ax.transAxes, fontsize=9, va="top",
                    color="white" if hit else "0.15",
                    bbox=dict(boxstyle="round,pad=0.2", lw=0,
                              fc="#e76f51" if hit else "#eeeeee"))
        # measure the token to place the next one; wrap at the right edge
        fig.canvas.draw_idle()
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        w = bb.width / ax.get_window_extent().width + 0.02
        if x + w > 1.0 and x > 0:
            x, y = 0.0, y - line_h
            t.set_position((x, y))
        x += w
        if y < 0.3:  # leave room for the metadata below
            ax.text(x, y, "…", transform=ax.transAxes, fontsize=9, va="top")
            break
    meta = (f"classes: {', '.join(row.get('image_classes') or []) or '—'}\n"
            f"{row.get('flickr_original_url', '')}")
    ax.text(0, 0.0, "\n".join(textwrap.wrap(meta, 70)), transform=ax.transAxes,
            fontsize=8, color="0.4", va="bottom")


def draw_grid(fig, rows: list[tuple[int, dict[str, Any]]], ncols: int) -> None:
    """Draw a page of thumbnails, each captioned with its question and majority answer."""
    fig.clear()
    nrows = max(1, -(-len(rows) // ncols))
    for k, (index, row) in enumerate(rows):
        ax = fig.add_subplot(nrows, ncols, k + 1)
        ax.imshow(row["image"].convert("RGB"))
        ax.axis("off")
        counts = Counter(a.strip().lower() for a in row.get("answers") or []).most_common(1)
        ans = f"→ {counts[0][0]} ({counts[0][1]}/10)" if counts else ""
        ax.set_title("\n".join(textwrap.wrap(f"#{index} {row['question']}", 38)[:2]) + f"\n{ans}",
                     fontsize=8)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, hspace=0.45, wspace=0.05)


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------

class Viewer:
    """Steps through a :class:`SampleCache`, one sample or one grid page at a time."""

    def __init__(self, cache: SampleCache, grid: int = 0, save_dir: Path | None = None):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.cache = cache
        self.grid = grid
        self.save_dir = save_dir
        self.pos = 0  # sample index (single view) or first sample of the page (grid view)
        size = (16, 10) if grid else (15, 8)
        self.fig = plt.figure(figsize=size)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    @property
    def step(self) -> int:
        return self.grid or 1

    def current(self) -> list[tuple[int, dict[str, Any]]]:
        """``(absolute index, row)`` pairs shown in the current frame."""
        out = []
        for i in range(self.pos, self.pos + self.step):
            row = self.cache.get(i)
            if row is None:
                break
            out.append((self.cache.offset + i, row))
        return out

    def render(self) -> bool:
        """Draw the current frame. Returns ``False`` if there is nothing to show."""
        rows = self.current()
        if not rows:
            return False
        if self.grid:
            draw_grid(self.fig, rows, ncols=min(4, self.grid))
            self.fig.suptitle(f"TextVQA · samples {rows[0][0]}–{rows[-1][0]}", fontsize=12)
        else:
            draw_sample(self.fig, rows[0][1], rows[0][0])
        self.fig.canvas.draw_idle()
        return True

    def save(self) -> Path:
        """Save the current frame as a PNG in ``save_dir`` (default: current directory)."""
        out = self.save_dir or Path(".")
        out.mkdir(parents=True, exist_ok=True)
        first = self.cache.offset + self.pos
        name = f"textvqa_{first:05d}" + (f"-{first + self.step - 1:05d}" if self.grid else "") + ".png"
        path = out / name
        self.fig.savefig(path, dpi=110)
        return path

    def on_key(self, event) -> None:
        if event.key in ("right", " "):
            if self.cache.get(self.pos + self.step) is not None:
                self.pos += self.step
                self.render()
        elif event.key == "left":
            self.pos = max(0, self.pos - self.step)
            self.render()
        elif event.key == "s":
            print(f"saved {self.save()}")
        elif event.key == "p":
            for index, row in self.current():
                print(describe(row, index))
        elif event.key == "q":
            self.plt.close(self.fig)

    def show(self) -> None:
        if self.render():
            self.plt.show()
        else:
            print("no samples matched")

    def export(self, n: int) -> None:
        """Save ``n`` samples (or pages, in grid mode) as PNGs, without a window."""
        for _ in range(n):
            if not self.render():
                break
            print(f"saved {self.save()}")
            self.pos += self.step


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Browse TextVQA samples",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    ap.add_argument("--start", type=int, default=0, help="index of the first sample to show")
    ap.add_argument("--grep", default=None, help="only questions containing this text")
    ap.add_argument("--shuffle", action="store_true", help="shuffle (buffered, 1000 samples)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", type=int, default=0, metavar="K",
                    help="show K thumbnails per page instead of one detailed sample")
    ap.add_argument("-n", type=int, default=10,
                    help="with --no-show: number of samples (or pages) to save")
    ap.add_argument("--save-dir", type=Path, default=None, help="where 's' / --no-show write PNGs")
    ap.add_argument("--no-show", dest="show", action="store_false",
                    help="don't open a window; save -n frames to --save-dir")
    ap.add_argument("--print", dest="print_only", action="store_true",
                    help="just print -n samples to the terminal (no matplotlib)")
    args = ap.parse_args(argv)

    stream = iter_samples(args.split, args.grep, args.shuffle, args.seed)
    cache = SampleCache(stream, start=args.start)

    if args.print_only:
        for i in range(args.n):
            row = cache.get(i)
            if row is None:
                break
            print(describe(row, cache.offset + i), end="\n\n")
    else:
        if not args.show:
            import matplotlib
            matplotlib.use("Agg")
        viewer = Viewer(cache, grid=args.grid, save_dir=args.save_dir)
        viewer.show() if args.show else viewer.export(args.n)

    # The streaming reader leaves background download threads that can keep
    # the interpreter alive after we are done; exit immediately instead.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
