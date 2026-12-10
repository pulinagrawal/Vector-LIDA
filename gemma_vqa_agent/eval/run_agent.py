"""Quick CLI: run a fixed-procedural-memory agent on held-out synthetic scenes.

Usage, from the repository root::

    python -m gemma_vqa_agent.eval.run_agent --embedder toy --test 60 -v
    python -m gemma_vqa_agent.eval.run_agent --embedder ollama --test 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gemma_vqa_agent.core.agent import VQAConfig, VQALidaAgent  # noqa: E402
from gemma_vqa_agent.core.embedders import make_embedder  # noqa: E402
from gemma_vqa_agent.core.environment import VQAEnvironment  # noqa: E402
from gemma_vqa_agent.data.synthetic import synthetic_samples  # noqa: E402


def main(argv=None):
    """CLI: evaluate on synthetic scenes.

    Returns:
        Held-out accuracy.
    """
    ap = argparse.ArgumentParser(description="LIDA VQA agent with active perception",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--test", type=int, default=30, help="held-out evaluation episodes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embedder", default="toy", choices=["ollama", "toy"])
    ap.add_argument("--ollama-model", default="embeddinggemma-2:740m")
    ap.add_argument("--toy-acuity", type=float, default=0.02,
                    help="toy embedder: min fraction of the view a blob must cover to be seen")
    ap.add_argument("--no-cache", dest="cache", action="store_false",
                    help="don't use the on-disk embedding cache (on by default for ollama)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.embedder == "ollama":
        embedder = make_embedder("ollama", model=args.ollama_model, cache=args.cache)
    else:
        embedder = make_embedder("toy", min_blob_fraction=args.toy_acuity)
    agent = VQALidaAgent(embedder, VQAConfig(seed=args.seed))
    test_env = VQAEnvironment(synthetic_samples(args.test, seed=args.seed + 10_000))
    results = agent.run(test_env)
    mean_cycles = len(agent.trace) / max(len(results), 1)
    print(f"[test]  episodes={args.test} accuracy={test_env.accuracy():.3f} mean cycles={mean_cycles:.1f}")
    if args.verbose:
        for r in results:
            acts = [t["action"] for t in agent.trace if t["episode"] == r["index"]]
            mark = "✓" if r["correct"] else "✗"
            print(f"  {mark} {r['question']!r} -> {r['answer']!r} (gt={r['ground_truth']!r}): "
                  f"{' → '.join(map(str, acts))}")
    return test_env.accuracy()


if __name__ == "__main__":
    main()
