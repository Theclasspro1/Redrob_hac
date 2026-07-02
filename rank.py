import argparse
import csv
import gzip
import json
import re
import sys
import time
from datetime import date

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print(
        "Missing dependency: scikit-learn. Install with:\n"
        "    pip install scikit-learn\n",
        file=sys.stderr,
    )
    raise


# ============================================================================
# JD text — embedded directly so the script is fully self-contained.
# Used for: (a) keyword lists below, derived by hand from this text, and
# (b) the TF-IDF semantic_score corpus.
# ============================================================================

JD_TEXT = """
Senior AI Engineer, Founding Team, Redrob AI. Own the intelligence layer of
Redrob's product: ranking, retrieval, and matching systems. Production
experience with embeddings-based retrieval systems (sentence-transformers,
OpenAI embeddings, BGE, E5) deployed to real users, handling embedding drift,
index refresh, and retrieval-quality regression in production. Production
experience with vector databases or hybrid search infrastructure: Pinecone,
Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS. Strong Python,
code quality matters. Hands-on experience designing evaluation frameworks for
ranking systems: NDCG, MRR, MAP, offline-to-online correlation, A/B test
interpretation. Nice to have: LLM fine-tuning (LoRA, QLoRA, PEFT),
learning-to-rank models, HR-tech background, distributed systems, large-scale
inference optimization, open-source contributions. We need a shipper, not a
pure researcher: scrappy product-engineering attitude, comfortable shipping a
working ranker in a week. Ideal candidate: 6-8 years total experience, 4-5
years in applied ML/AI roles at product companies, not pure services. Has
shipped at least one end-to-end ranking, search, or recommendation system to
real users at meaningful scale. Strong opinions on retrieval (hybrid vs
dense), evaluation (offline vs online), and LLM integration. Located in or
willing to relocate to Pune or Noida; Hyderabad, Mumbai, Delhi NCR also
welcome. Notice period under 30 days strongly preferred.
"""

# ============================================================================
# Keyword vocabularies — hand-derived from the JD text above, verified against
# the real dataset in exploratory analysis (see README_methodology.md section 2).
# ============================================================================

VECTOR_DB_KEYWORDS = [
    "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch",
    "elasticsearch", "vector database", "vector store", "vector db",
    "hybrid search infrastructure",
]
RETRIEVAL_KEYWORDS = [
    "retrieval", "hybrid search", "semantic search", "recommendation system",
    "recommender system", "ranking system", "search system", "matching system",
]
EVAL_KEYWORDS = [
    "ndcg", "mrr", r"\bmap\b", "mean average precision",
    "evaluation framework", "offline-to-online", "a/b test", "ab test",
]
# Generic production vocabulary — DELIBERATELY NOT used as a standalone score.
# Measured at 72% hit rate across the whole pool (62.8% with zero ML relevance),
# so it only counts when it co-occurs with an ML/retrieval keyword in the SAME
# career_history entry. See technical_score().
PRODUCTION_KEYWORDS = [
    "production", "deployed", "serving", "shipped", "real users",
    "at scale", "live system", "in prod",
]
# Rare, JD-exact phrasing. Hit rate 0.01% pool-wide, but 8x enriched in the
# top signal-combo cohort. Used only as a small confidence-multiplier nudge,
# never as a standalone score axis.
TIGHT_PRODUCTION_PHRASES = [
    "embedding drift", "index refresh", "retrieval-quality regression",
    "model serving", "inference latency",
]
LANGCHAIN_ONLY_KEYWORDS = ["langchain", "openai api"]
CV_SPEECH_ROBOTICS_KEYWORDS = [
    "computer vision", "speech recognition", "robotics", "image classification",
    "object detection", "speech-to-text", "autonomous",
]
NLP_IR_KEYWORDS = ["nlp", "natural language", "information retrieval", "ranking", "retrieval", "embeddings"]
RESEARCH_TITLE_KEYWORDS = ["research scientist", "research engineer", "ml researcher", "applied scientist"]

CONSULTING_FIRMS = {"tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"}
SERVICE_INDUSTRIES = {"it services", "consulting"}
TECH_PRODUCT_INDUSTRIES = {
    "software", "fintech", "food delivery", "e-commerce", "edtech", "saas",
    "ai/ml", "adtech", "healthtech", "gaming", "healthtech ai",
    "conversational ai", "ai services", "voice ai", "internet", "insurance tech",
}
PREFERRED_CITIES = {"pune", "noida", "hyderabad", "mumbai", "delhi"}

# Weights — JD-priority-derived, NOT fitted to data (there is no ground truth
# in this bundle to fit against). See README_methodology.md section 5.
W_TECH = 0.30
W_BEHAVIORAL = 0.25
W_PRODUCT = 0.15
W_AVAILABILITY = 0.10
W_SEMANTIC = 0.10
CONFIDENCE_CAP = 1.4
PENALTY_CAP = 0.50

TODAY = date.today()


# ============================================================================
# IO
# ============================================================================

def load_candidates(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ============================================================================
# Text helpers
# ============================================================================

def _contains_any(text, keywords):
    return any(re.search(kw, text) for kw in keywords)


def full_blob(c):
    """Whole-profile lowercase text. Used ONLY for rare/specific keyword sets
    (vector DB names, eval metric names, tight production phrases) where a
    false positive from unrelated context is very unlikely."""
    parts = [
        c["profile"].get("summary", ""),
        c["profile"].get("headline", ""),
        c["profile"].get("current_title", ""),
        " ".join(s["name"] for s in c.get("skills", [])),
        " ".join(ch.get("description", "") for ch in c.get("career_history", [])),
    ]
    return " ".join(parts).lower()


def role_texts(c):
    """List of per-role text blobs (title + description), used for same-role
    co-occurrence checks (e.g. production_context_score) where whole-document
    bag-of-words would be too noisy."""
    return [
        (ch.get("title", "") + " " + ch.get("description", "")).lower()
        for ch in c.get("career_history", [])
    ]


# ============================================================================
# Hard excludes
# ============================================================================

def honeypot_reasons(c):
    """Profile-internal-consistency checks. Two verified against the real
    dataset (tenure mismatch: 23 hits, zero-duration expertise: 21 hits);
    a few more defensive checks included even though they had zero hits in
    our sample — cheap to check, no downside."""
    reasons = []
    sig = c["redrob_signals"]
    prof = c["profile"]

    total_months = sum(ch.get("duration_months", 0) for ch in c.get("career_history", []))
    yoe_months = prof.get("years_of_experience", 0) * 12
    if total_months > yoe_months + 24:  # 2-year slack for overlapping roles
        reasons.append(f"career history sums to {total_months/12:.1f}y vs stated {prof.get('years_of_experience')}y experience")

    for s in c.get("skills", []):
        if s.get("proficiency") == "expert" and s.get("duration_months", 0) == 0:
            reasons.append(f"'expert' in {s['name']} with 0 months used")
            break

    # NOTE: an "expected salary min > max" check was tried here and removed —
    # verified against the real dataset, it hit ~19% of the ENTIRE pool, which
    # means it's just noisy synthetic data, not a honeypot signal (only ~80
    # honeypots exist total, i.e. 0.08% of the pool). Including it would have
    # mass-excluded real candidates. Left as a comment as a warning against
    # re-adding it without re-checking the hit rate first.

    for e in c.get("education", []):
        if e.get("end_year", 0) < e.get("start_year", 0):
            reasons.append("education end_year before start_year")
            break

    return reasons


def is_pure_research_no_production(c):
    """Conservative — only fires when BOTH a strong research-title signal AND
    a total absence of any production-context language are true. Research-
    flavored titles are rare in this dataset (~0.3%), so false positives from
    this check should be rare."""
    title = c["profile"].get("current_title", "").lower()
    is_research_titled = any(kw in title for kw in RESEARCH_TITLE_KEYWORDS)
    if not is_research_titled:
        # also check if EVERY career_history title looks research-flavored
        titles = [ch.get("title", "").lower() for ch in c.get("career_history", [])]
        if not titles or not all(any(kw in t for kw in RESEARCH_TITLE_KEYWORDS) for t in titles):
            return False
    blob = full_blob(c)
    has_any_production_evidence = _contains_any(blob, PRODUCTION_KEYWORDS) or _contains_any(blob, TIGHT_PRODUCTION_PHRASES)
    return not has_any_production_evidence


# ============================================================================
# Score components
# ============================================================================

def technical_score(c):
    blob = full_blob(c)
    roles = role_texts(c)

    has_vec = _contains_any(blob, VECTOR_DB_KEYWORDS)
    has_retrieval = _contains_any(blob, RETRIEVAL_KEYWORDS)
    has_eval = _contains_any(blob, EVAL_KEYWORDS)
    has_tight_phrase = _contains_any(blob, TIGHT_PRODUCTION_PHRASES)

    # production_context: a production word and an ML/retrieval word in the
    # SAME role entry, not just anywhere in the profile (see module docstring
    # on why whole-document matching was rejected — 72% generic hit rate).
    ml_kw_pattern = VECTOR_DB_KEYWORDS + RETRIEVAL_KEYWORDS + EVAL_KEYWORDS
    has_production_context = any(
        _contains_any(role, ml_kw_pattern) and _contains_any(role, PRODUCTION_KEYWORDS)
        for role in roles
    )

    python_skill = next((s for s in c.get("skills", []) if s["name"].strip().lower() == "python"), None)
    prof_map = {"beginner": 0.3, "intermediate": 0.6, "advanced": 0.85, "expert": 1.0}
    python_score = prof_map.get(python_skill["proficiency"], 0.0) if python_skill else 0.0

    score = (
        0.30 * has_vec
        + 0.30 * has_retrieval
        + 0.20 * has_eval
        + 0.10 * python_score
        + 0.10 * has_production_context
    )

    flags = {
        "vector_db": has_vec, "retrieval": has_retrieval, "eval_framework": has_eval,
        "production_context": has_production_context, "tight_phrase": has_tight_phrase,
        "python_score": round(python_score, 2),
    }
    return min(score, 1.0), flags


def _recency_bucket(last_active_str):
    try:
        d = date.fromisoformat(last_active_str)
    except (TypeError, ValueError):
        return 0.1, None
    days = (TODAY - d).days
    if days <= 30:
        return 1.0, days
    if days <= 90:
        return 0.7, days
    if days <= 180:
        return 0.4, days
    return 0.1, days


def behavioral_score(c):
    sig = c["redrob_signals"]
    response_rate = sig.get("recruiter_response_rate", 0.0)
    recency_score, days_inactive = _recency_bucket(sig.get("last_active_date"))

    gh = sig.get("github_activity_score", -1)
    github_linked = gh != -1
    github_norm = (gh / 100.0) if github_linked else 0.0

    interview_completion = sig.get("interview_completion_rate", 0.0)
    offer_acceptance = sig.get("offer_acceptance_rate", -1)
    offer_norm = offer_acceptance if offer_acceptance != -1 else 0.5  # neutral default, no history

    score = (
        0.35 * response_rate
        + 0.25 * recency_score
        + 0.15 * (0.3 + 0.7 * github_norm if github_linked else 0.0)
        + 0.15 * interview_completion
        + 0.10 * offer_norm
    )
    flags = {
        "response_rate": response_rate, "days_inactive": days_inactive,
        "github_linked": github_linked, "github_activity": gh,
        "interview_completion": interview_completion, "offer_acceptance": offer_acceptance,
    }
    return min(score, 1.0), flags


_NOTICE_BUCKETS = [(0, 1.0), (30, 0.9), (60, 0.6), (90, 0.4), (120, 0.25), (150, 0.15), (180, 0.05)]


def _notice_score(days):
    for threshold, val in _NOTICE_BUCKETS:
        if days <= threshold:
            return val
    return 0.05


def availability_score(c):
    sig = c["redrob_signals"]
    prof = c["profile"]

    notice = _notice_score(sig.get("notice_period_days", 90))

    city = prof.get("location", "").split(",")[0].strip().lower()
    in_preferred_city = city in PREFERRED_CITIES
    willing = sig.get("willing_to_relocate", False)
    is_india = prof.get("country", "") == "India"

    if in_preferred_city:
        location_score = 1.0
    elif is_india and willing:
        location_score = 0.6
    elif is_india:
        location_score = 0.3
    elif willing:
        location_score = 0.25  # outside India + willing — JD says case-by-case, no visa sponsorship
    else:
        location_score = 0.1

    open_to_work = 1.0 if sig.get("open_to_work_flag") else 0.5

    score = 0.40 * notice + 0.35 * location_score + 0.25 * open_to_work
    flags = {
        "notice_period_days": sig.get("notice_period_days"), "in_preferred_city": in_preferred_city,
        "willing_to_relocate": willing, "open_to_work": sig.get("open_to_work_flag"),
    }
    return min(score, 1.0), flags


def product_score(c):
    """Years spent in tech-product industries (Software, Fintech, E-commerce,
    EdTech, SaaS, AI/ML, etc.) vs. services (IT Services, Consulting) or
    traditional non-tech (Manufacturing, Conglomerate, Paper Products...).
    Saturates at 5 years — matches the JD's '4-5 years at product companies'
    framing."""
    product_months = sum(
        ch.get("duration_months", 0)
        for ch in c.get("career_history", [])
        if ch.get("industry", "").lower() in TECH_PRODUCT_INDUSTRIES
    )
    product_years = product_months / 12.0
    score = min(product_years / 5.0, 1.0)
    return score, {"product_years": round(product_years, 1)}


def semantic_score_batch(blobs):
    """TF-IDF + cosine similarity against the JD text. This is the DEFAULT,
    dependency-light path (no model download, no network, ever). See module
    docstring for why this is TF-IDF rather than a neural embedding model.
    Use semantic_score_batch_precomputed() instead if you've run
    precompute_embeddings.py offline and want real semantic embeddings."""
    corpus = [JD_TEXT] + blobs
    vec = TfidfVectorizer(max_features=8000, stop_words="english")
    matrix = vec.fit_transform(corpus)
    sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    return sims  # already in [0, 1]


def semantic_score_batch_precomputed(candidate_ids, embeddings_path):
    """Load embeddings produced by precompute_embeddings.py (run OFFLINE,
    separately, before the ranking step) and compute cosine similarity to the
    JD embedding. Zero network, zero model loading, zero GPU at ranking time —
    just an array load and a matrix-vector multiply, which is what makes this
    safe to use under the 5-minute/16GB/no-network ranking constraint.

    Falls back to a neutral score (0.0) with a warning for any candidate_id
    missing from the embeddings file (e.g. dataset changed since precompute
    was run) rather than crashing the whole ranking run."""
    data = np.load(embeddings_path, allow_pickle=True)
    stored_ids = list(data["candidate_ids"])
    id_to_row = {cid: i for i, cid in enumerate(stored_ids)}
    embeddings = data["embeddings"]
    jd_vec = data["jd_embedding"]

    sims = np.zeros(len(candidate_ids), dtype=np.float32)
    n_missing = 0
    for i, cid in enumerate(candidate_ids):
        row = id_to_row.get(cid)
        if row is None:
            n_missing += 1
            continue
        sims[i] = float(np.dot(embeddings[row], jd_vec))  # both pre-normalized -> cosine sim

    if n_missing:
        print(f"WARNING: {n_missing} candidates not found in {embeddings_path}; "
              f"scored 0.0 for semantic_score. Re-run precompute_embeddings.py if "
              f"the candidate file changed.", file=sys.stderr)
    # cosine sim of normalized vectors can be slightly negative; clip to [0,1] for consistency with TF-IDF version
    return np.clip(sims, 0.0, 1.0)


# ============================================================================
# Anti-pattern penalty (graduated — NOT hard excludes, per design discussion)
# ============================================================================

def anti_pattern_penalty(c):
    penalty = 0.0
    reasons = []

    industries = [ch.get("industry", "").lower() for ch in c.get("career_history", [])]
    companies = [ch.get("company", "").lower() for ch in c.get("career_history", [])]
    has_product_exp = any(i in TECH_PRODUCT_INDUSTRIES for i in industries)
    all_service = industries and all(
        i in SERVICE_INDUSTRIES or any(f in comp for f in CONSULTING_FIRMS)
        for i, comp in zip(industries, companies)
    )
    if all_service and not has_product_exp:
        penalty += 0.25
        reasons.append("consulting/services-only career, no product-company experience")

    durations = [ch.get("duration_months", 0) for ch in c.get("career_history", [])]
    if len(durations) >= 3 and (sum(durations) / len(durations)) < 18:
        penalty += 0.10
        reasons.append("average tenure under 18 months across roles (job-hopping pattern)")

    current_title = c["profile"].get("current_title", "").lower()
    current_role_months = next(
        (ch.get("duration_months", 0) for ch in c.get("career_history", []) if ch.get("is_current")), 0
    )
    if any(kw in current_title for kw in ["architect", "lead", "manager", "head"]) and current_role_months > 18:
        penalty += 0.10
        reasons.append("18+ months in an architecture/lead/management title — may not be writing production code")

    blob = full_blob(c)
    has_langchain_only = _contains_any(blob, LANGCHAIN_ONLY_KEYWORDS)
    has_pre_llm_evidence = _contains_any(blob, VECTOR_DB_KEYWORDS) or _contains_any(blob, EVAL_KEYWORDS)
    if has_langchain_only and not has_pre_llm_evidence:
        penalty += 0.15
        reasons.append("LangChain/OpenAI-API-only signal with no pre-LLM-era production ML evidence")

    has_cv_speech_robotics = _contains_any(blob, CV_SPEECH_ROBOTICS_KEYWORDS)
    has_nlp_ir = _contains_any(blob, NLP_IR_KEYWORDS)
    if has_cv_speech_robotics and not has_nlp_ir:
        penalty += 0.10
        reasons.append("CV/speech/robotics background without NLP/IR exposure")

    return min(penalty, PENALTY_CAP), reasons


def confidence_multiplier(tech_flags, product_years):
    conf = 1.0
    if tech_flags["vector_db"]:
        conf += 0.1
    if tech_flags["retrieval"]:
        conf += 0.1
    if tech_flags["eval_framework"]:
        conf += 0.1
    if product_years > 4:
        conf += 0.1
    if tech_flags["tight_phrase"]:
        conf += 0.1
    return min(conf, CONFIDENCE_CAP)


# ============================================================================
# Reasoning generation — reads ONLY from the stored debug dict, never
# recomputed independently of the score. This is what guarantees rank
# consistency and zero hallucination (Stage 4 checks).
# ============================================================================

def generate_reasoning(c, debug, rank, total_kept):
    prof = c["profile"]
    yoe = prof.get("years_of_experience")
    title = prof.get("current_title")
    tech = debug["tech_flags"]
    beh = debug["behavioral_flags"]
    avail = debug["availability_flags"]
    prod_years = debug["product_years"]
    penalties_reasons = debug["penalty_reasons"]

    matched = []
    if tech["vector_db"]:
        matched.append("vector database")
    if tech["retrieval"]:
        matched.append("retrieval/ranking")
    if tech["eval_framework"]:
        matched.append("evaluation frameworks (NDCG/MAP)")
    if tech["production_context"]:
        matched.append("production deployment of that work")
    matched_str = ", ".join(matched) if matched else "no strong technical-keyword match"

    response_pct = round(beh["response_rate"] * 100)
    days_inactive = beh["days_inactive"]
    recency_str = f"active {days_inactive}d ago" if days_inactive is not None else "activity unknown"

    base = (
        f"{title}, {yoe}y experience, {prod_years}y at product-type companies. "
        f"Matches on {matched_str}. {response_pct}% recruiter response rate, {recency_str}."
    )

    concerns = list(penalties_reasons)
    if avail["notice_period_days"] and avail["notice_period_days"] > 30:
        concerns.append(f"{avail['notice_period_days']}-day notice period")
    if not avail["in_preferred_city"] and not avail["willing_to_relocate"]:
        concerns.append("not in a preferred city and not open to relocation")

    if rank <= 10:
        tone = base + (f" Minor note: {concerns[0]}." if concerns else " No significant concerns identified.")
    elif rank <= 50:
        tone = base + (f" Worth noting: {'; '.join(concerns[:2])}." if concerns else "")
    else:
        filler = " Included as a lower-confidence fill given remaining concerns: " + "; ".join(concerns) if concerns else " Borderline inclusion — partial signal match only."
        tone = base + filler

    return tone.strip()


# ============================================================================
# Main pipeline
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description="Rank candidates against the Redrob JD.")
    ap.add_argument("--candidates", required=True, help="Path to candidates.jsonl or .jsonl.gz")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--top", type=int, default=100, help="Number of rows to output (default 100; spec requires exactly 100 for real submission)")
    ap.add_argument("--explain", default=None, help="Comma-separated candidate_ids to print full score breakdowns + overall rank for, even if outside top N")
    ap.add_argument("--embeddings", default=None,
                     help="Path to a .npz file from precompute_embeddings.py. If given, uses "
                          "real precomputed semantic embeddings instead of TF-IDF for "
                          "semantic_score. Optional — script works fine without it.")
    args = ap.parse_args()
    explain_ids = set(args.explain.split(",")) if args.explain else set()

    t0 = time.time()
    records = []
    blobs = []
    n_seen = 0
    n_excluded_honeypot = 0
    n_excluded_research = 0

    for c in load_candidates(args.candidates):
        n_seen += 1
        hp_reasons = honeypot_reasons(c)
        if hp_reasons:
            n_excluded_honeypot += 1
            if c["candidate_id"] in explain_ids:
                print(f"\n=== EXPLAIN {c['candidate_id']} ===", file=sys.stderr)
                print(f"  current_title: {c['profile']['current_title']}", file=sys.stderr)
                print(f"  EXCLUDED as honeypot. Reasons: {hp_reasons}", file=sys.stderr)
            continue
        if is_pure_research_no_production(c):
            n_excluded_research += 1
            if c["candidate_id"] in explain_ids:
                print(f"\n=== EXPLAIN {c['candidate_id']} ===", file=sys.stderr)
                print(f"  current_title: {c['profile']['current_title']}", file=sys.stderr)
                print(f"  EXCLUDED as pure-research-no-production.", file=sys.stderr)
            continue
        records.append(c)
        blobs.append(full_blob(c))

    t_load = time.time()
    print(f"[load+filter] {n_seen} read, {n_excluded_honeypot} honeypot-excluded, "
          f"{n_excluded_research} pure-research-excluded, {len(records)} scored. "
          f"({t_load - t0:.2f}s)", file=sys.stderr)

    if args.embeddings:
        print(f"[semantic] using precomputed embeddings from {args.embeddings}", file=sys.stderr)
        print("[semantic] WARNING: this path was tested against the real 100k dataset and found "
              "to reward generic 'AI-curious' decoy profiles (Marketing/Operations/HR Manager "
              "boilerplate) ABOVE the pool median, while not reliably distinguishing real "
              "technical relevance. NOT recommended for submission. See README_methodology.md "
              "Section 9 for the full evidence. Defaulting to no --embeddings flag (TF-IDF) is "
              "the tested-safe path.", file=sys.stderr)
        candidate_ids = [c["candidate_id"] for c in records]
        semantic_scores = semantic_score_batch_precomputed(candidate_ids, args.embeddings) if records else []
    else:
        print("[semantic] no --embeddings given, falling back to TF-IDF (run precompute_embeddings.py for real semantic embeddings)", file=sys.stderr)
        semantic_scores = semantic_score_batch(blobs) if records else []
    t_semantic = time.time()
    print(f"[semantic] {len(records)} profiles scored in {t_semantic - t_load:.2f}s", file=sys.stderr)

    scored = []
    for c, sem in zip(records, semantic_scores):
        tech, tech_flags = technical_score(c)
        beh, beh_flags = behavioral_score(c)
        avail, avail_flags = availability_score(c)
        prod, prod_flags = product_score(c)
        penalty, penalty_reasons = anti_pattern_penalty(c)
        conf = confidence_multiplier(tech_flags, prod_flags["product_years"])

        base_score = (
            W_TECH * tech + W_BEHAVIORAL * beh + W_PRODUCT * prod
            + W_AVAILABILITY * avail + W_SEMANTIC * sem - penalty
        )
        final_score = max(base_score, 0.0) * conf

        debug = {
            "tech_flags": tech_flags, "behavioral_flags": beh_flags,
            "availability_flags": avail_flags, "product_years": prod_flags["product_years"],
            "semantic": round(float(sem), 4), "penalty": penalty, "penalty_reasons": penalty_reasons,
            "confidence": conf,
        }
        scored.append((c, round(final_score, 4), debug))  # round BEFORE sort, so tie-break matches written values

    t_score = time.time()
    print(f"[score] {len(scored)} candidates scored ({t_score - t_semantic:.2f}s)", file=sys.stderr)

    scored.sort(key=lambda x: (-x[1], x[0]["candidate_id"]))

    if explain_ids:
        for overall_rank, (c, score, debug) in enumerate(scored, start=1):
            if c["candidate_id"] in explain_ids:
                print(f"\n=== EXPLAIN {c['candidate_id']} ===", file=sys.stderr)
                print(f"  current_title: {c['profile']['current_title']}", file=sys.stderr)
                print(f"  overall_rank: {overall_rank} of {len(scored)} (would be in top-{args.top}: {overall_rank <= args.top})", file=sys.stderr)
                print(f"  final_score: {score}", file=sys.stderr)
                for k, v in debug.items():
                    print(f"  {k}: {v}", file=sys.stderr)

    top_n = scored[: args.top]
    if len(top_n) < args.top:
        print(f"WARNING: only {len(top_n)} candidates available after filtering, "
              f"fewer than requested top={args.top}.", file=sys.stderr)

    rows = []
    for i, (c, score, debug) in enumerate(top_n, start=1):
        reasoning = generate_reasoning(c, debug, i, len(top_n))
        rows.append([c["candidate_id"], i, score, reasoning])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        writer.writerows(rows)

    t_end = time.time()
    print(f"[write] {len(rows)} rows -> {args.out} ({t_end - t_score:.2f}s)", file=sys.stderr)
    print(f"[total] {t_end - t0:.2f}s wall-clock", file=sys.stderr)


if __name__ == "__main__":
    main()