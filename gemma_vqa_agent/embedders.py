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

``EmbeddingGemma2Embedder``
    The real back-end: ``google/embeddinggemma-2`` (740M parameters, Gemma-4
    based) through Sentence Transformers. Text, image, video and audio share a
    768-d Matryoshka space that can be truncated to 512/256/128 dimensions.

``OllamaEmbedder``
    The same model served by a local Ollama server (``embeddinggemma-2:740m``,
    NVFP4-quantised, MLX runner). It runs in Ollama's own process on the GPU, so
    it needs neither PyTorch nor the model's memory inside the agent's process.

``ToyEmbedder``
    A tiny deterministic stand-in that "understands" the synthetic
    coloured-shapes scenes from :func:`gemma_vqa_agent.environment.synthetic_samples`.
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
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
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
    repeatedly during evaluation, images are not cached because every crop is
    different).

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
        text+images (EmbeddingGemma 2 does) can override this.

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


class EmbeddingGemma2Embedder(Embedder):
    """``google/embeddinggemma-2`` through Sentence Transformers.

    Texts are encoded with the prompts shipped in the model's
    ``config_sentence_transformers.json``: ``"SearchQuery"``
    (``"task: search result | query: "``) for ``kind="query"`` and
    ``"Document"`` (``"title: none | text: "``) for ``kind="document"``.
    Images take no prompt, as the model card specifies.

    Requirements: ``sentence-transformers>=6.1``, ``transformers`` with
    EmbeddingGemma 2 support, and ``torchvision`` (needed by the model's
    image/video processor).

    Args:
        model_id: Hugging Face model id or local path.
        truncate_dim: Matryoshka dimension (768, 512, 256 or 128). ``None``
            keeps the native 768.
        device: torch device string; auto-detects CUDA, then Apple MPS, then CPU.
        batch_size: Encode batch size. Each fixation embeds one fovea plus up
            to ``grid**2`` parafoveal thumbnails, so keep this small on machines
            with limited memory.

    Notes:
        The model card warns against float16, so the model runs in bfloat16 on
        CUDA devices that support it and float32 everywhere else.
    """

    default_temperature = 0.02

    def __init__(self, model_id: str = "google/embeddinggemma-2", truncate_dim: int | None = None,
                 device: str | None = None, batch_size: int = 8):
        super().__init__()
        import torch
        from sentence_transformers import SentenceTransformer

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        logger.info(f"Loading {model_id} on {device} ({dtype})")
        self.model = SentenceTransformer(model_id, device=device, truncate_dim=truncate_dim,
                                         model_kwargs={"torch_dtype": dtype})
        self.batch_size = batch_size
        # Sentence Transformers 6 renamed get_sentence_embedding_dimension.
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self._dim = truncate_dim or get_dim() or 768

    @property
    def dim(self) -> int:
        """Embedding dimensionality (``truncate_dim`` if set, else 768)."""
        return self._dim

    def _encode(self, inputs, **kwargs) -> np.ndarray:
        """Run ``SentenceTransformer.encode`` with normalised numpy output.

        Args:
            inputs: List of strings or PIL images.
            **kwargs: Extra ``encode`` arguments (e.g. ``prompt_name``).
        """
        return np.asarray(self.model.encode(inputs, batch_size=self.batch_size, **kwargs,
                                            normalize_embeddings=True, convert_to_numpy=True,
                                            show_progress_bar=False), dtype=np.float32)

    def _embed_texts(self, texts, kind):
        """Encode texts with the model's query or document prompt."""
        return self._encode(texts, prompt_name="SearchQuery" if kind == "query" else "Document")

    def _embed_images(self, images):
        """Encode images; no prompt is applied to non-text inputs."""
        return self._encode(list(images))


class OllamaEmbedder(Embedder):
    """EmbeddingGemma 2 served by a local `Ollama <https://ollama.com>`_ server.

    Uses ``POST /api/embed``. Texts are sent as strings with the same prompts the
    Sentence Transformers back-end uses (``"task: search result | query: "`` for
    ``kind="query"``, ``"title: none | text: "`` for ``kind="document"``).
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


def make_embedder(name: str, **kwargs) -> Embedder:
    """Construct an embedder by name.

    Args:
        name: ``"gemma"`` (aliases ``"embeddinggemma2"``, ``"embeddinggemma-2"``)
            or ``"toy"``.
        **kwargs: Passed to :class:`EmbeddingGemma2Embedder`, :class:`OllamaEmbedder`
            (``model``, ``host``, ...) or :class:`ToyEmbedder` (``min_blob_fraction``).

    Returns:
        An :class:`Embedder` instance.

    Raises:
        ValueError: For an unknown name.
    """
    if name in ("gemma", "embeddinggemma2", "embeddinggemma-2"):
        return EmbeddingGemma2Embedder(**kwargs)
    if name == "ollama":
        return OllamaEmbedder(**kwargs)
    if name == "toy":
        return ToyEmbedder(**kwargs)
    raise ValueError(f"Unknown embedder {name!r}; expected 'gemma', 'ollama' or 'toy'")
