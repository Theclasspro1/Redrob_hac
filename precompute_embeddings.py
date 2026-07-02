#!/usr/bin/env python3
"""
If you want to run this:

    pip install sentence-transformers
    python precompute_embeddings.py --candidates candidates.jsonl --out embeddings.npz
    python rank.py --candidates candidates.jsonl --out submission.csv --embeddings embeddings.npz

IMPORTANT — environment note: this script needs to download model weights
from huggingface.co on first run. It won't run inside network-sandboxed
environments that block that domain.

Output size: ~100k candidates x 384 dims x 4 bytes (float32) ≈ 150MB.
"""

import argparse
import sys
import time

import numpy as np

# Import JD_TEXT and full_blob from rank.py so there is exactly one source of
# truth for "what text represents the JD" and "what text represents a
# candidate" — the precompute step and the ranking step must agree on this.
from rank import JD_TEXT, full_blob, load_candidates


def _auto_prefixes(model_name):
    """E5 and BGE models are trained for ASYMMETRIC retrieval (short query vs
    long passage) and need specific prefixes to get their real retrieval-tuned
    behavior — using them without these throws away most of the benefit over
    a generic symmetric-similarity model like all-MiniLM-L6-v2. Auto-detected
    from the model name; override with --query-prefix/--passage-prefix if
    using a different convention or a model not covered here."""
    name = model_name.lower()
    if "e5" in name:
        return "query: ", "passage: "
    if "bge" in name:
        return "Represent this sentence for searching relevant passages: ", ""
    return "", ""  # generic/symmetric models (MiniLM, mpnet, etc.) — no prefix


def main():
    ap = argparse.ArgumentParser(description="Offline: precompute JD + candidate embeddings.")
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True, help="Output .npz path, e.g. embeddings.npz")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                     help="Any sentence-transformers model name. all-MiniLM-L6-v2 was TESTED "
                          "AND REJECTED on this dataset (see README_methodology.md Section 9) — "
                          "it's a symmetric-similarity model, not retrieval-tuned. Worth trying "
                          "BAAI/bge-small-en-v1.5 or intfloat/e5-base-v2 instead, which are "
                          "trained specifically for asymmetric query-passage retrieval.")
    ap.add_argument("--query-prefix", default=None,
                     help="Prefix prepended to the JD text before encoding. Auto-detected from "
                          "--model if not given. Pass '' explicitly to disable auto-detection.")
    ap.add_argument("--passage-prefix", default=None,
                     help="Prefix prepended to each candidate text before encoding. Auto-detected "
                          "from --model if not given. Pass '' explicitly to disable auto-detection.")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    auto_q, auto_p = _auto_prefixes(args.model)
    query_prefix = args.query_prefix if args.query_prefix is not None else auto_q
    passage_prefix = args.passage_prefix if args.passage_prefix is not None else auto_p
    print(f"Model: {args.model}", file=sys.stderr)
    print(f"Query prefix:   {query_prefix!r}", file=sys.stderr)
    print(f"Passage prefix: {passage_prefix!r}", file=sys.stderr)
    print("(Both empty is correct/expected for generic symmetric models like MiniLM/mpnet. "
          "For E5/BGE, these should be non-empty — if they're empty for one of those, the "
          "model name didn't match auto-detection; pass --query-prefix/--passage-prefix "
          "explicitly per that model's documented convention.)", file=sys.stderr)

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "Missing dependency. This script needs sentence-transformers, which is "
            "intentionally NOT in the ranking step's requirements.txt (the ranking step "
            "must not depend on it). Install separately for this offline step:\n"
            "    pip install sentence-transformers\n",
            file=sys.stderr,
        )
        raise

    print(f"Loading model {args.model} (downloads from huggingface.co on first run)...", file=sys.stderr)
    t0 = time.time()
    model = SentenceTransformer(args.model)
    print(f"  model loaded in {time.time()-t0:.1f}s", file=sys.stderr)

    print("Encoding JD...", file=sys.stderr)
    jd_embedding = model.encode([query_prefix + JD_TEXT], normalize_embeddings=True)[0]

    print("Loading + encoding candidates (this is the slow part, GPU helps a lot)...", file=sys.stderr)
    ids = []
    blobs = []
    for c in load_candidates(args.candidates):
        ids.append(c["candidate_id"])
        blobs.append(passage_prefix + full_blob(c))

    t1 = time.time()
    embeddings = model.encode(
        blobs, batch_size=args.batch_size, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True,
    ).astype(np.float32)
    print(f"  encoded {len(ids)} candidates in {time.time()-t1:.1f}s", file=sys.stderr)

    np.savez_compressed(
        args.out,
        candidate_ids=np.array(ids, dtype=object),
        embeddings=embeddings,
        jd_embedding=jd_embedding.astype(np.float32),
        model_name=np.array(args.model),
        query_prefix=np.array(query_prefix),
        passage_prefix=np.array(passage_prefix),
    )
    print(f"Saved {args.out} ({embeddings.nbytes / 1e6:.1f}MB for embeddings array)", file=sys.stderr)
    print(f"Total offline time: {time.time()-t0:.1f}s — this does NOT count against the "
          f"5-minute ranking-step budget.", file=sys.stderr)


if __name__ == "__main__":
    main()