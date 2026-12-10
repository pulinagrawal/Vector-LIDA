"""Regression test: accuracy of the untrained agent on the synthetic dataset with EmbeddingGemma 2.

This reproduces the reference evaluation::

    python -m gemma_vqa_agent.eval.evaluate --embedder ollama --seeds 0 1 2 --train 0 --test 100

which scores 96% (288 / 300). The test fails if a change to the agent lowers that.
Each seed runs a fresh agent through :meth:`VQALidaAgent.run`, so the full
cognitive cycle (PM → ACS → Behavior → SMS) is what is measured.

It needs ``embeddinggemma-2:740m`` on a local Ollama server, so it runs only with
``RUN_OLLAMA=1``. Embeddings are cached on disk (``GEMMA_VQA_CACHE``, default
``.cache/embeddings`` at the repository root): the first run takes about an hour,
later ones about 20 s. The default is relative to *this checkout*, so a git
worktree starts with an empty cache; point ``GEMMA_VQA_CACHE`` at the main
checkout's ``.cache/embeddings`` to reuse it.
"""
import logging
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gemma_vqa_agent.core.agent import VQAConfig, VQALidaAgent  # noqa: E402
from gemma_vqa_agent.core.embedders import make_embedder  # noqa: E402
from gemma_vqa_agent.core.environment import VQAEnvironment  # noqa: E402
from gemma_vqa_agent.data.sources import load_synthetic  # noqa: E402

SEEDS = (0, 1, 2)
N_TEST = 100            # held-out questions per seed
MIN_ACCURACY = 0.96     # reference result: 288 / 300


@pytest.mark.skipif(os.environ.get("RUN_OLLAMA") != "1",
                    reason="set RUN_OLLAMA=1 to run with embeddinggemma-2 on a local Ollama server")
def test_synthetic_accuracy_does_not_regress():
    """The untrained agent answers at least 96% of the synthetic test questions correctly."""
    logging.disable(logging.INFO)  # the environment logs every answer at INFO
    try:
        embedder = make_embedder("ollama", cache=True)
        correct, per_seed = 0, {}
        for seed in SEEDS:
            agent = VQALidaAgent(embedder, VQAConfig(seed=seed))
            env = VQAEnvironment(load_synthetic("test", N_TEST, seed, None))
            agent.run(env)
            per_seed[seed] = sum(bool(r["correct"]) for r in env.results)
            correct += per_seed[seed]
    finally:
        logging.disable(logging.NOTSET)
    accuracy = correct / (N_TEST * len(SEEDS))
    assert accuracy >= MIN_ACCURACY, (
        f"accuracy {accuracy:.3f} ({correct}/{N_TEST * len(SEEDS)}) is below {MIN_ACCURACY}; "
        f"correct per seed: {per_seed}")
