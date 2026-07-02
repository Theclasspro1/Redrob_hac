#!/usr/bin/env python3
"""
diagnose_semantic.py — sanity-check the real embedding semantic scores against
technical relevance across the WHOLE pool, not just a few hand-picked candidates.

"""

import argparse
import json
import sys

import numpy as np

from rank import VECTOR_DB_KEYWORDS, RETRIEVAL_KEYWORDS, EVAL_KEYWORDS, full_blob, _contains_any, load_candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--embeddings", required=True)
    args = ap.parse_args()

    data = np.load(args.embeddings, allow_pickle=True)
    stored_ids = list(data["candidate_ids"])
    id_to_row = {cid: i for i, cid in enumerate(stored_ids)}
    embeddings = data["embeddings"]
    jd_vec = data["jd_embedding"]

    sims = []
    signal_counts = []
    n_missing = 0

    for c in load_candidates(args.candidates):
        row = id_to_row.get(c["candidate_id"])
        if row is None:
            n_missing += 1
            continue
        sim = float(np.dot(embeddings[row], jd_vec))
        blob = full_blob(c)
        count = (
            int(_contains_any(blob, VECTOR_DB_KEYWORDS))
            + int(_contains_any(blob, RETRIEVAL_KEYWORDS))
            + int(_contains_any(blob, EVAL_KEYWORDS))
        )
        sims.append(sim)
        signal_counts.append(count)

    sims = np.array(sims)
    signal_counts = np.array(signal_counts)

    print(f"n={len(sims)} (missing from embeddings file: {n_missing})")
    print()
    print("Overall semantic-score distribution:")
    print(f"  min={sims.min():.4f}  p25={np.percentile(sims,25):.4f}  median={np.median(sims):.4f}  "
          f"p75={np.percentile(sims,75):.4f}  max={sims.max():.4f}  std={sims.std():.4f}")
    print()
    print("Mean semantic score, grouped by # of technical keyword signals present (0-3):")
    print("  (THIS IS THE KEY CHECK: if the embedding signal is doing its job, this should")
    print("   climb monotonically from group 0 to group 3. If it's flat or non-monotonic,")
    print("   the semantic score isn't tracking technical relevance the way we want it to.)")
    for k in range(4):
        mask = signal_counts == k
        if mask.sum() > 0:
            print(f"  {k} signals present: n={mask.sum():6d}  mean_semantic={sims[mask].mean():.4f}  std={sims[mask].std():.4f}")

    corr = np.corrcoef(sims, signal_counts)[0, 1]
    print()
    print(f"Correlation(semantic_score, # technical signals) = {corr:.3f}")
    print("  (Near 0 or negative = the embedding signal isn't capturing technical relevance at all.")
    print("   This matters because semantic_score is currently 10% of the weighted formula —")
    print("   if it's not correlated with relevance, it's adding noise, not signal.)")


if __name__ == "__main__":
    main()