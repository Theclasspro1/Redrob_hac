#!/usr/bin/env python3
"""
find_quiet_matches.py — the real test of whether semantic_score is earning its
weight. Finds candidates with zero technical keyword signal (no vector_db,
retrieval, or eval keyword match) but unusually high embedding semantic score.


"""

import argparse
import json

import numpy as np

from rank import VECTOR_DB_KEYWORDS, RETRIEVAL_KEYWORDS, EVAL_KEYWORDS, full_blob, _contains_any, load_candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    data = np.load(args.embeddings, allow_pickle=True)
    stored_ids = list(data["candidate_ids"])
    id_to_row = {cid: i for i, cid in enumerate(stored_ids)}
    embeddings = data["embeddings"]
    jd_vec = data["jd_embedding"]

    candidates = []
    for c in load_candidates(args.candidates):
        blob = full_blob(c)
        has_signal = (
            _contains_any(blob, VECTOR_DB_KEYWORDS)
            or _contains_any(blob, RETRIEVAL_KEYWORDS)
            or _contains_any(blob, EVAL_KEYWORDS)
        )
        if has_signal:
            continue  # we only care about the ZERO-keyword group here
        row = id_to_row.get(c["candidate_id"])
        if row is None:
            continue
        sim = float(np.dot(embeddings[row], jd_vec))
        candidates.append((sim, c["candidate_id"], c["profile"]["current_title"]))

    candidates.sort(reverse=True)
    print(f"Top {args.top} highest-semantic candidates with ZERO technical keyword matches:\n")
    for sim, cid, title in candidates[: args.top]:
        print(f"  {cid}  semantic={sim:.4f}  title={title!r}")
    print(f"\n(for comparison, the overall pool's semantic scores ranged 0.343-0.75, median ~0.516)")
    print("Send these candidate_ids back for a manual profile read.")


if __name__ == "__main__":
    main()