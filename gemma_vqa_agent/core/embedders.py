"""Embedding back-ends for the EmbeddingGemma 2 VQA agent.

The agent is model-agnostic: everything it perceives is mapped into one joint
text/image embedding space through the :class:`Embedder` interface:

* ``embed_texts(texts, kind)`` -> ``(N, D)`` L2-normalised array
* ``embed_images(images)``     -> ``(N, D)`` L2-normalised array

Because all outputs are unit vectors, a dot product between any two of them is
their cosine similarity. This is what makes cross-modal reasoning possible:
the similarity of a question embedding and an image-crop embedding measures
"how relevant is this region to the question", and the similarity of a
hypothesis embedding ("<question> Answer: <choice>") and a crop measures "how
much does this region support this answer".

Implementations:

``OllamaEmbedder``
    The real back-end: EmbeddingGemma 2 (740M parameters, Gemma-4 based) served
    by a local Ollama server (``embeddinggemma-2:740m``, NVFP4-quantised, MLX
    runner). Text and images share a 768-d space. It runs in Ollama's own
    process on the GPU, so it needs neither PyTorch nor the model's memory
    inside the agent's process.

``ToyEmbedder``
    A tiny deterministic stand-in that "understands" the synthetic
    coloured-shapes scenes from :func:`gemma_vqa_agent.data.synthetic.synthetic_samples`.
    It exists so the cognitive machinery can be tested offline, without
    downloading or running a 740M-parameter model. It is not a model of vision.

Example:
    >>> emb = make_embedder("toy")
    >>> q = emb.embed_text("What shape is the red object?")
    >>> q.shape == (emb.dim,)
    True
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from lidapy.utils import get_logger

logger = get_logger(__name__)


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Scale vectors to unit L2 norm.

    Args:
        x: Array of vectors (any shape); normalisation is along ``axis``.
        axis: Axis holding the vector components.

    Returns:
        ``float32`` array of the same shape. Zero vectors stay (numerically) zero
        instead of producing NaNs.
    """
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.clip(norm, 1e-12, None)


class Embedder(ABC):
    """Abstract joint text/image embedder.

    Subclasses implement :meth:`_embed_texts`, :meth:`_embed_images` and
    :attr:`dim`; this base class adds input validation, L2 normalisation and an
    in-memory cache for text embeddings (questions and hypotheses are embedded
    repeatedly within a run). For a cache of texts *and* images that persists
    across runs, wrap an embedder in :class:`CachedEmbedder`.

    Attributes:
        default_temperature: Softmax temperature suited to this embedder's
            range of cosine-similarity differences. Used by the agent when
            ``VQAConfig.temperature`` is ``None``.
    """

    default_temperature: float = 0.02

    def __init__(self):
        self._text_cache: dict[tuple[str, str], np.ndarray] = {}

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimensionality ``D`` of the embedding space."""

    def fingerprint(self) -> dict:
        """Everything that determines this embedder's output for a given input.

        :class:`CachedEmbedder` keeps one cache per fingerprint, so two
        embedders may share cached vectors only if their fingerprints are equal.
        Subclasses must add every setting that changes the vectors (model
        weights, prompts, preprocessing parameters).
        """
        return {"class": type(self).__name__}

    @abstractmethod
    def _embed_texts(self, texts: Sequence[str], kind: str) -> np.ndarray:
        """Embed raw texts (no caching / normalisation needed).

        Args:
            texts: Non-empty sequence of unique strings.
            kind: ``"query"`` or ``"document"``; back-ends with asymmetric
                retrieval prompts use it to pick the prompt.

        Returns:
            ``(len(texts), dim)`` array.
        """

    @abstractmethod
    def _embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Embed RGB PIL images.

        Args:
            images: Non-empty sequence of RGB images.

        Returns:
            ``(len(images), dim)`` array.
        """

    def embed_texts(self, texts: Iterable[str], kind: str = "query") -> np.ndarray:
        """Embed several texts, using and filling the text cache.

        Args:
            texts: Strings to embed. Duplicates are embedded once.
            kind: ``"query"`` (questions, hypotheses: things that search for
                matching images) or ``"document"`` (things being searched).

        Returns:
            ``(N, dim)`` array of unit vectors, in input order.

        Raises:
            ValueError: If ``kind`` is not ``"query"`` or ``"document"``.
        """
        if kind not in ("query", "document"):
            raise ValueError(f"kind must be 'query' or 'document', got {kind!r}")
        texts = list(texts)
        missing = [t for t in dict.fromkeys(texts) if (kind, t) not in self._text_cache]
        if missing:
            for t, e in zip(missing, l2_normalize(self._embed_texts(missing, kind))):
                self._text_cache[(kind, t)] = e
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._text_cache[(kind, t)] for t in texts])

    def embed_text(self, text: str, kind: str = "query") -> np.ndarray:
        """Embed a single text; see :meth:`embed_texts`.

        Returns:
            ``(dim,)`` unit vector.
        """
        return self.embed_texts([text], kind)[0]

    def embed_images(self, images: Iterable[Image.Image]) -> np.ndarray:
        """Embed several images (converted to RGB first).

        Args:
            images: PIL images of any mode/size; the back-end handles resizing.

        Returns:
            ``(N, dim)`` array of unit vectors, in input order.
        """
        images = [im.convert("RGB") for im in images]
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(self._embed_images(images))

    def embed_image(self, image: Image.Image) -> np.ndarray:
        """Embed a single image; see :meth:`embed_images`.

        Returns:
            ``(dim,)`` unit vector.
        """
        return self.embed_images([image])[0]

    def embed_composite(self, text: str | None, images: Sequence[Image.Image] = (),
                        image_embeddings: Sequence[np.ndarray] | None = None) -> np.ndarray:
        """Embed a text together with several images as ONE vector.

        Base implementation: the normalised sum of the text's query embedding and
        the image embeddings. Back-ends that natively embed interleaved
        text+images can override this.

        Args:
            text: Optional text (e.g. the question).
            images: Images to include.
            image_embeddings: Precomputed embeddings of ``images`` (same order),
                which the base implementation uses to avoid re-embedding.

        Returns:
            ``(dim,)`` unit vector (zero vector if nothing is given).
        """
        parts = []
        if text:
            parts.append(self.embed_text(text, kind="query"))
        if image_embeddings is not None:
            parts.extend(np.asarray(e, dtype=np.float32) for e in image_embeddings)
        elif images:
            parts.extend(self.embed_images(images))
        if not parts:
            return np.zeros(self.dim, dtype=np.float32)
        return l2_normalize(np.sum(parts, axis=0))


class OllamaEmbedder(Embedder):
    """EmbeddingGemma 2 served by a local `Ollama <https://ollama.com>`_ server.

    Uses ``POST /api/embed``. Texts are sent as strings with the model's prompts
    (``"task: search result | query: "`` for ``kind="query"``,
    ``"title: none | text: "`` for ``kind="document"``).
    Images are sent as ``{"image": <base64 PNG>}`` inputs, with no prompt.

    Args:
        model: Ollama model name.
        host: Ollama server URL.
        batch_size: Inputs per request.
        timeout: Seconds to wait for one request.

    Raises:
        ConnectionError: If the server can't be reached or doesn't have ``model``
            (checked once, at construction).
    """

    default_temperature = 0.02
    QUERY_PROMPT = "task: search result | query: "
    DOCUMENT_PROMPT = "title: none | text: "

    def __init__(self, model: str = "embeddinggemma-2:740m", host: str = "http://localhost:11434",
                 batch_size: int = 16, timeout: float = 300.0):
        super().__init__()
        self.model, self.host = model, host.rstrip("/")
        self.batch_size, self.timeout = batch_size, timeout
        self._dim = len(self._post(["dimension probe"])[0])
        logger.info(f"Using Ollama {model} at {host} ({self._dim}-d)")

    @property
    def dim(self) -> int:
        """Embedding dimensionality reported by the server (768)."""
        return self._dim

    def fingerprint(self) -> dict:
        """Model name, the model's content digest, and the text prompts.

        The digest comes from ``/api/tags``, so re-pulling a changed model under
        the same tag gives a new fingerprint (and a fresh cache).
        """
        return {**super().fingerprint(), "model": self.model, "digest": self._model_digest(),
                "query_prompt": self.QUERY_PROMPT, "document_prompt": self.DOCUMENT_PROMPT, "dim": self._dim}

    def _model_digest(self) -> str | None:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=self.timeout) as resp:
                models = json.load(resp).get("models", [])
        except (urllib.error.URLError, ValueError):
            models = []
        for m in models:
            if self.model in (m.get("name"), m.get("model")):
                return m.get("digest")
        logger.warning(f"No digest for Ollama model {self.model}; cache keyed by name only")
        return None

    def _post(self, inputs: list) -> np.ndarray:
        """Embed ``inputs`` (strings or ``{"image": ...}`` dicts) in batches."""
        out = []
        for i in range(0, len(inputs), self.batch_size):
            body = json.dumps({"model": self.model, "input": inputs[i:i + self.batch_size]}).encode()
            req = urllib.request.Request(f"{self.host}/api/embed", body, {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    out.extend(json.load(resp)["embeddings"])
            except urllib.error.HTTPError as e:
                raise ConnectionError(f"Ollama {self.model}: HTTP {e.code} {e.read().decode()[:200]}") from e
            except urllib.error.URLError as e:
                raise ConnectionError(f"Ollama server not reachable at {self.host} ({e.reason})") from e
        return np.asarray(out, dtype=np.float32)

    @staticmethod
    def _image_input(image: Image.Image) -> dict:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        return {"image": base64.b64encode(buf.getvalue()).decode()}

    def _embed_texts(self, texts, kind):
        """Embed texts with the query or document prompt."""
        prompt = self.QUERY_PROMPT if kind == "query" else self.DOCUMENT_PROMPT
        return self._post([prompt + t for t in texts])

    def _embed_images(self, images):
        """Embed images (sent as PNG); no prompt."""
        return self._post([self._image_input(im) for im in images])


# ---------------------------------------------------------------------------
# Toy embedder for the synthetic coloured-shapes world (tests / offline demo)
# ---------------------------------------------------------------------------

#: Colours used by the synthetic scenes (name -> RGB).
PALETTE = {
    "red": (220, 40, 40),
    "green": (40, 170, 60),
    "blue": (40, 80, 220),
    "yellow": (235, 210, 40),
    "purple": (140, 60, 180),
    "orange": (245, 140, 30),
}

#: Shapes used by the synthetic scenes.
SHAPES = ("circle", "square", "triangle")


class ToyEmbedder(Embedder):
    """Deterministic, model-free embedder aligned for the synthetic scenes.

    Layout of the embedding vector (``dim = 6 + 3 + 18 + 8 + 1 = 36``):

    ======================  =====================================================
    block                   meaning
    ======================  =====================================================
    colours (6)             one dimension per :data:`PALETTE` colour
    shapes (3)              one dimension per :data:`SHAPES` entry
    conjunctions (18)       one per colour x shape pair, so "blue circle" is
                            bound rather than just "blue" + "circle"
    hashed words (8)        every other word, hashed with a small weight, so
                            unrelated texts are not identical
    bias (1)                constant, so no vector is all zeros
    ======================  =====================================================

    Images: every saturated pixel close to a palette colour counts towards that
    colour. For each colour blob, the ratio of its pixel count to its bounding
    box area guesses the shape (square > 0.9 > circle > 0.65 > triangle). Each
    blob adds its share of coloured pixels to its colour, shape and
    conjunction dimensions.

    Texts: bag of colour/shape words (weight 1). A text that names exactly one
    colour and one shape (e.g. a hypothesis "What shape is the red object?
    Answer: circle") also activates that conjunction.

    Acuity: with ``min_blob_fraction > 0``, a blob covering less than that
    fraction of the image is invisible. Small objects then only show up once
    the agent zooms in, much like EmbeddingGemma 2, whose full-image view of
    small objects is ambiguous. That makes the toy useful for testing whether
    *looking* is learned.

    Limitations: blobs clipped by a crop border can be mis-classified (a
    clipped circle may look like a triangle), and same-coloured objects merge
    into one blob. Fine for exercising the agent, not for benchmarking it.
    """

    default_temperature = 0.05
    _HASH_DIMS = 8

    def __init__(self, min_blob_fraction: float = 0.0):
        super().__init__()
        self.min_blob_fraction = min_blob_fraction
        self.colors = list(PALETTE)
        self.vocab = self.colors + list(SHAPES)
        self.conj = [(c, s) for c in self.colors for s in SHAPES]
        self._palette = np.array([PALETTE[c] for c in self.colors], dtype=np.float32)

    @property
    def dim(self) -> int:
        """Embedding dimensionality (36)."""
        return len(self.vocab) + len(self.conj) + self._HASH_DIMS + 1

    def fingerprint(self) -> dict:
        """Class plus the acuity limit, the only setting that changes the vectors."""
        return {**super().fingerprint(), "min_blob_fraction": self.min_blob_fraction}

    def _embed_texts(self, texts, kind):
        """Bag-of-words encoding; ``kind`` is ignored (the toy is symmetric)."""
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            words = [w.strip("?.,!:;'\"").lower() for w in text.split()]
            for w in words:
                if w in self.vocab:
                    out[i, self.vocab.index(w)] += 1.0
                elif w:
                    h = int(hashlib.md5(w.encode()).hexdigest(), 16) % self._HASH_DIMS
                    out[i, len(self.vocab) + len(self.conj) + h] += 0.05
            cs = [w for w in words if w in PALETTE]
            ss = [w for w in words if w in SHAPES]
            if len(set(cs)) == 1 and len(set(ss)) == 1:
                out[i, self._conj_index(cs[0], ss[0])] += 1.0
            out[i, -1] = 0.05
        return out

    def _conj_index(self, color, shape):
        """Index of the ``(color, shape)`` conjunction dimension."""
        return len(self.vocab) + self.conj.index((color, shape))

    def _embed_images(self, images):
        """Colour-mass + fill-ratio shape encoding (see class docstring)."""
        out = np.zeros((len(images), self.dim), dtype=np.float32)
        for i, im in enumerate(images):
            px = np.asarray(im, dtype=np.float32)
            flat = px.reshape(-1, 3)
            sat = flat.max(1) - flat.min(1)
            dists = np.linalg.norm(flat[:, None, :] - self._palette[None], axis=2)
            nearest = dists.argmin(1)
            colored = (sat > 80) & (dists.min(1) < 90)
            total = max(int(colored.sum()), 1)
            h, w = px.shape[:2]
            for ci, color in enumerate(self.colors):
                mask = (colored & (nearest == ci)).reshape(h, w)
                n = int(mask.sum())
                if n < max(4, self.min_blob_fraction * h * w):  # specks / below acuity
                    continue
                frac = n / total
                out[i, ci] += frac
                ys, xs = np.nonzero(mask)
                fill = n / ((np.ptp(ys) + 1) * (np.ptp(xs) + 1))
                shape = "square" if fill > 0.9 else "circle" if fill > 0.65 else "triangle"
                out[i, self.vocab.index(shape)] += frac
                out[i, self._conj_index(color, shape)] += frac
            out[i, -1] = 0.05
        return out


# ---------------------------------------------------------------------------
# Persistent, content-addressed embedding cache
# ---------------------------------------------------------------------------

#: Default cache directory, ``.cache/embeddings`` at the repository root (git-ignored);
#: override with the ``GEMMA_VQA_CACHE`` environment variable.
DEFAULT_CACHE_DIR = Path(os.environ.get("GEMMA_VQA_CACHE",
                                        Path(__file__).resolve().parents[2] / ".cache" / "embeddings"))


class CachedEmbedder(Embedder):
    """Wraps any :class:`Embedder` with an on-disk cache of its raw vectors.

    The cache is **content-addressed**: an image's key is a SHA-256 of its
    mode, size and raw pixel bytes; a text's key is a SHA-256 of its kind and
    string. Nothing about *where* an input came from (episode, crop box,
    seed) is part of the key, so a change to the agent or the environment can
    never return a stale vector: different pixels are simply a miss.

    What *can* go stale is the model, so each fingerprint of the wrapped
    embedder (:meth:`Embedder.fingerprint`) gets its own folder under
    ``cache_dir``, named by a hash of the fingerprint, with the fingerprint
    written to ``fingerprint.json`` inside it for inspection.

    Storage (numpy only, no database)::

        <cache_dir>/ollamaembedder-<hash>/
            fingerprint.json
            <timestamp>-<pid>-<id>.bin    one append-only segment per writer

    A segment is a flat array of fixed-size records (32-byte key + ``dim``
    float32s). Each :class:`CachedEmbedder` appends only to its own new
    segment, so concurrent processes (e.g. one per seed) never write to the
    same file and need no locking. At start-up every existing segment is
    memory-mapped and only its keys are read into an index; vectors are read
    from disk on demand. A truncated last record (a crash mid-write) is
    ignored, because only whole records are mapped. Vectors written by
    *another* live process are not seen until the next start-up; such an input
    is embedded again, and the duplicate is harmless.

    The wrapper caches at the ``_embed_*`` level, below the base class, so
    normalisation and the in-memory text cache behave exactly as before. It
    exposes the wrapped embedder's ``dim`` and ``default_temperature``.

    Args:
        inner: The embedder whose outputs are cached.
        cache_dir: Parent directory of the per-fingerprint cache folders.

    Attributes:
        hits / misses: Counts of inputs served from / added to the cache.
        path: The cache folder for this fingerprint.
    """

    def __init__(self, inner: Embedder, cache_dir: str | Path = DEFAULT_CACHE_DIR):
        super().__init__()
        self.inner = inner
        self.default_temperature = inner.default_temperature
        self.hits = self.misses = 0
        fp = json.dumps(inner.fingerprint(), sort_keys=True, indent=1)
        self.path = Path(cache_dir) / f"{type(inner).__name__.lower()}-{hashlib.sha256(fp.encode()).hexdigest()[:16]}"
        self.path.mkdir(parents=True, exist_ok=True)
        if not (self.path / "fingerprint.json").exists():
            (self.path / "fingerprint.json").write_text(fp + "\n")
        self._record = np.dtype([("key", "V32"), ("vec", "<f4", (inner.dim,))])
        self._segments: list[np.memmap] = []
        self._index: dict[bytes, tuple[int, int]] = {}  # key -> (segment, row) on disk
        self._new: dict[bytes, np.ndarray] = {}         # vectors this instance added
        for seg in sorted(self.path.glob("*.bin")):
            n = seg.stat().st_size // self._record.itemsize  # whole records only
            if n:
                mm = np.memmap(seg, dtype=self._record, mode="r", shape=(n,))
                s = len(self._segments)
                self._segments.append(mm)
                for row, key in enumerate(mm["key"]):
                    self._index.setdefault(bytes(key), (s, row))
        self._writer = None  # this instance's segment, opened on the first miss
        logger.info(f"Embedding cache {self.path} ({len(self)} vectors)")

    @property
    def dim(self) -> int:
        return self.inner.dim

    def fingerprint(self) -> dict:
        return self.inner.fingerprint()

    def __len__(self) -> int:
        return len(self._index) + len(self._new)

    @staticmethod
    def _image_key(image: Image.Image) -> bytes:
        h = hashlib.sha256(f"image|{image.mode}|{image.size[0]}x{image.size[1]}|".encode())
        h.update(image.tobytes())
        return h.digest()

    @staticmethod
    def _text_key(text: str, kind: str) -> bytes:
        return hashlib.sha256(f"text|{kind}|{text}".encode()).digest()

    def _lookup(self, key: bytes) -> np.ndarray | None:
        if key in self._new:
            return self._new[key]
        if key in self._index:
            s, row = self._index[key]
            return np.array(self._segments[s]["vec"][row])
        return None

    def _store(self, keys: list[bytes], vecs: np.ndarray):
        if self._writer is None:
            name = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:8]}.bin"
            self._writer = open(self.path / name, "ab")
        records = np.empty(len(keys), dtype=self._record)
        records["key"] = keys
        records["vec"] = vecs
        self._writer.write(records.tobytes())
        self._writer.flush()
        self._new.update(zip(keys, vecs))

    def _cached(self, keys: list[bytes], inputs: list, embed) -> np.ndarray:
        """Look up ``keys``; embed the missing ``inputs`` in one batch and store them."""
        found = {k: v for k in dict.fromkeys(keys) if (v := self._lookup(k)) is not None}
        missing = {k: x for k, x in zip(keys, inputs) if k not in found}  # dedupes within the batch
        self.hits += sum(k in found for k in keys)
        self.misses += len(missing)
        if missing:
            vecs = np.asarray(embed(list(missing.values())), dtype=np.float32)
            if vecs.shape != (len(missing), self.dim):
                raise ValueError(f"{type(self.inner).__name__} returned {vecs.shape}, expected ({len(missing)}, {self.dim})")
            self._store(list(missing), vecs)
            found.update(zip(missing, vecs))
        return np.stack([found[k] for k in keys])

    def _embed_texts(self, texts, kind):
        return self._cached([self._text_key(t, kind) for t in texts], list(texts),
                            lambda xs: self.inner._embed_texts(xs, kind))

    def _embed_images(self, images):
        return self._cached([self._image_key(im) for im in images], list(images), self.inner._embed_images)

    def embed_composite(self, text, images=(), image_embeddings=None):
        if type(self.inner).embed_composite is not Embedder.embed_composite:
            return self.inner.embed_composite(text, images, image_embeddings)  # native composite: not cached
        return super().embed_composite(text, images, image_embeddings)

    def close(self):
        """Close this instance's segment file; the cache stays usable read-only from memory."""
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def make_embedder(name: str, cache: bool | str | Path = False, **kwargs) -> Embedder:
    """Construct an embedder by name.

    Args:
        name: ``"ollama"`` or ``"toy"``.
        cache: ``False`` for no persistent cache, ``True`` for
            :class:`CachedEmbedder` in :data:`DEFAULT_CACHE_DIR`, or a directory.
        **kwargs: Passed to :class:`OllamaEmbedder` (``model``, ``host``, ...) or
            :class:`ToyEmbedder` (``min_blob_fraction``).

    Returns:
        An :class:`Embedder` instance.

    Raises:
        ValueError: For an unknown name.
    """
    if name == "ollama":
        emb = OllamaEmbedder(**kwargs)
    elif name == "toy":
        emb = ToyEmbedder(**kwargs)
    else:
        raise ValueError(f"Unknown embedder {name!r}; expected 'ollama' or 'toy'")
    if cache:
        emb = CachedEmbedder(emb, DEFAULT_CACHE_DIR if cache is True else cache)
    return emb
