# Redrob Candidate Ranking — Methodology & Architecture

**Status:** Implemented and tested against the real 100k-row dataset. Weights are JD-priority-derived starting values, not finally tuned.
**Purpose of this doc:** single source of truth for the team — what the dataset actually looks like, what we tried and rejected, what we settled on, and why. Built to be slide-able.

---

## Executive summary

We built a deterministic, fully-explainable ranker — no learned model, no retrieval funnel, no LLM calls at ranking time. Every candidate gets five interpretable sub-scores (technical, behavioral, availability, product-company experience, semantic) plus a graduated anti-pattern penalty and a capped confidence bonus for hitting multiple JD-defining signals at once. Two categories — internally-impossible "honeypot" profiles and zero-production-evidence pure researchers — are hard-excluded before scoring; everything else is penalized, never filtered, because the JD hedges on most of its disqualifiers and a hard filter risks losing a real positive. Every score traces back to a stored `debug` dict, which is also what generates the reasoning string — so the rank and the explanation can never contradict each other. Tested end-to-end on the real 100k candidate pool: 82 seconds, ~2.7GB RAM, output passes the official validator, and a hand-built eval set (Section 8) confirms the system avoids the exact decoy pattern the bundle's own bad example warned about, while not being fooled by a honeypot that wears every "right" keyword. `semantic_score` runs on TF-IDF by design, not by default-and-forgot: we built and fully tested a real-embedding upgrade path (Section 9) and found it conclusively worse — it rated generic "tried ChatGPT for productivity" decoy profiles above the pool's own median similarity, while TF-IDF correctly buries the same decoys. The upgrade path is kept and documented as a tested negative result, not shipped.

---

## 1. The problem in one paragraph

Rank the top 100 of 100,000 candidates against a Founding Senior AI Engineer JD, output as a CSV with per-candidate reasoning. Ranking step must run in ≤5 min, ≤16GB RAM, CPU-only, no network. Scored against hidden ground truth (0.50×NDCG@10 + 0.30×NDCG@50 + 0.15×MAP + 0.05×P@10). Disqualified outright if reproduction fails, or if more than 10% of the top 100 are honeypots — regardless of score. The dataset is deliberately adversarial: it's built to fool keyword matchers and naive embedding similarity with buzzword-stuffed irrelevant resumes, and to reward quietly-qualified candidates who never use the JD's vocabulary.

---

## 2. What the dataset actually looks like (verified, not assumed)

Every number below was measured directly against the real 100,000-row `candidates.jsonl` — not inferred from the schema or guessed.

### Population
- **75,113 (75%) India-based**, rest spread across USA, Australia, Canada, UK, Germany, Singapore, UAE (~2,400–10,000 each).
- Years of experience: mean 7.2, median 6.8 — centered right around the JD's target band.
- Industry mix (`current_industry`): IT Services 29.9%, Software 22.4%, Manufacturing 22.3%, Conglomerate 7.6%, Paper Products 7.5%, Fintech 2.8%, Food Delivery 2.5%, E-commerce 1.5%, Consulting 1.3%, EdTech 0.6%. **Most of the pool is not in a tech-product company at all** — it's largely traditional/manufacturing and IT-services workers, by design.

### The "real fit" signal is extremely rare
We tagged each candidate for four JD-defining traits: a named vector DB (Pinecone/Weaviate/Qdrant/Milvus/FAISS/etc.), a retrieval/semantic-search mention, an evaluation-framework mention (NDCG/MAP/MRR), and >4 years outside an IT-services industry.

| # of 4 signals present | candidates | % of pool |
|---|---|---|
| 0 | 37,700 | 37.7% |
| 1 | 52,781 | 52.8% |
| 2 | 5,780 | 5.8% |
| 3 | 3,671 | 3.7% |
| **all 4** | **68** | **0.068%** |

Only 68 candidates out of 100,000 hit every JD-defining signal at once. This matches the JD's own framing — it explicitly says it expects ~10 great matches, not 1,000 maybes — and is the single strongest piece of evidence for using a **multiplicative confidence bonus** for full signal co-occurrence rather than a pure additive score (additive sums can't tell "one excellent all-round candidate" apart from "four mediocre partial matches that happen to sum the same").

### Behavioral signals — checked individually before trusting them
| Signal | Distribution | Verdict |
|---|---|---|
| `github_activity_score` | **64.6% have no GitHub linked at all** (-1). Among the 35.4% who do, median is 28.4 — moderate-to-high, not clustered low. | Model as **two separate signals**: a binary "linked or not" + a continuous activity score for the linked subset. A single linear scale would hide the real story. |
| `recruiter_response_rate` | Mean 0.437, median 0.44, broadly spread. Only 4.2% are below 0.10. | Genuinely continuous and informative across its whole range — not just a "flag the bottom 5%" trigger. |
| `notice_period_days` | Discretized into buckets: 90d (31.1%), 60d (24.4%), 120d (17.6%), 30d (13.8%), 150d (13.0%). | Spread enough to be useful; score by bucket, not by raw day-count. |
| `last_active_date` (recency) | ≤30d: 14.9% · ≤90d cum.: 43.2% · ≤180d cum.: 82.8% · **>180d: 17.2%** | Real graded signal with a meaningful "stale" tail (17%) that matches the JD's explicit "inactive 6+ months → unhirable" language. |
| `open_to_work_flag` | True: 35.3% / False: 64.7% | Splits the pool meaningfully — a genuinely valuable filter, not noise. |
| `willing_to_relocate` | True: 28.8% / False: 71.2% | Most candidates are neither in a JD-preferred city nor willing to move — confirms low overall geographic match, consistent with the JD's "few real matches" framing. |
| India city distribution | **Near-perfectly uniform** — every major Indian city sits at ~4,100–4,300 candidates. JD-preferred cities (Pune, Noida, Hyderabad, Mumbai, Delhi NCR) = ~28% of the India pool. | Location is a real but modest signal — combine with relocation-willingness rather than using as a hard gate; don't overweight geography. |

### Honeypots — verified, data-grounded heuristics (replacing an earlier idea that didn't work)
An early draft proposed flagging honeypots via `current_year - company_founded_year >= tenure`. **That field doesn't exist anywhere in the schema or the data** — confirmed by direct grep. Replaced with two heuristics actually verified against the real dataset:
- **Tenure-sum mismatch**: total `career_history[].duration_months` significantly exceeds `years_of_experience × 12` → **23 candidates** caught.
- **Zero-duration expertise**: `skills[].proficiency == "expert"` with `duration_months == 0` → **21 candidates** caught.

These don't cover all ~80 honeypots the brief mentions, but they're real and immediately usable; more profile-internal-consistency checks (salary range, notice period, assessment scores vs. skill duration) are worth exploring the same way.

### "Production" emphasis — tested, and the obvious approach failed
The JD repeats "production" heavily, so we tested a keyword feature built on generic SWE vocabulary (`production`, `deployed`, `serving`, `users`, `scale`, `latency`, `monitoring`, `A/B test`):

| Keyword set | Hit rate | Of those hits, % with ANY ML/retrieval signal |
|---|---|---|
| Generic SWE production vocabulary | **72.2%** of the entire pool | Only 13% — meaning **62.8% of the whole pool** trips this with zero ML relevance. |
| JD's exact phrasing (`embedding drift`, `index refresh`, `retrieval-quality regression`, `model serving`, `inference latency`) | **0.01%** (10 candidates) | — |

Generic production language is said by almost everyone (any backend/data engineer) and would have diluted, not sharpened, the ranking. The exact JD phrasing is too sparse to be a standalone score, but is highly enriched (**8 of the 68 elite candidates — ~12% — vs. 0.01% base rate**) inside the already-narrow top group. **Decision: don't add a standalone `production_score`.** Instead, fold production-context into `technical_score` (only counts when a production word and an ML/retrieval keyword appear in the *same* `career_history` entry, not anywhere in the document), and use the rare exact-phrase match as a small extra flag inside the confidence multiplier.

---

## 3. Architecture (frozen)

```
for candidate in candidates:
    if honeypot(candidate):                          # hard exclude — fabricated, not a weak signal
        continue
    if pure_research_only(candidate) and no_production_evidence(candidate):
        continue                                      # the one JD disqualifier stated without a carve-out

    tech         = technical_score(candidate)         # vector_db + retrieval + eval + python + production-context
    behavioral   = behavioral_score(candidate)        # response_rate, recency, github (linked + activity), interview/offer rates
    availability = availability_score(candidate)      # notice bucket + (location tier OR relocate willingness) + open_to_work
    product      = product_score(candidate)           # years at tech-product vs. traditional vs. services industries
    semantic     = semantic_score(candidate)           # precomputed JD-embedding cosine similarity — capped weight, never a gate

    penalties    = anti_pattern_penalty(candidate)     # graduated — consulting, job-hopping, stale-coder, framework-only
    confidence   = confidence_multiplier(candidate)    # capped bonus for co-occurrence of vec_db+retrieval+eval+product_exp,
                                                         # plus the rare exact-phrase production flag

    base_score   = Wt*tech + Wb*behavioral + Wp*product + Wa*availability + Ws*semantic - penalties
    final_score  = base_score * confidence

    store(candidate, final_score, debug={
        "tech": tech, "behavioral": behavioral, "availability": availability,
        "product": product, "semantic": semantic, "penalties": penalties, "confidence": confidence,
    })

sort descending → top 100 → generate_reasoning() [reads straight from debug dict] → export_csv() → validate_submission.py
```

**No retrieval funnel, no FAISS, no LightGBM/XGBoost, no extra layers.**

---

## 4. What we tried and explicitly ruled out

| Idea | Why it sounded reasonable | Why it's out |
|---|---|---|
| FAISS vector index for retrieval | Standard for large-scale semantic search | Overkill at 100k candidates — exact brute-force cosine similarity in `numpy` is fast enough; FAISS adds a dependency and a "keep the index under 5GB" constraint for no real benefit at this scale. |
| Dense/BM25 retrieval funnel (top-1000 pre-filter before scoring) | Standard cascade architecture, keeps things fast | The 5-minute budget doesn't require it — scoring all 100k directly is well within budget. More importantly, gating on embedding similarity to JD text **recreates the keyword-stuffing trap in embedding space**: a real candidate who described their work in plain language could be cut before ever being scored. |
| LightGBM/XGBoost learned ranker | "Best-practice" LTR architecture | **There is no ground-truth relevance label anywhere in the bundle.** Training would mean self-labeling from our own heuristic, which adds opacity without adding real signal, and is hard to defend in the Stage 5 interview ("why trust the model" has no good answer if it was trained on our own scoring function). |
| Hard-filtering soft disqualifiers (consulting background, title-chasing, etc.) | Simple, removes noise early | The JD hedges on most of these ("probably won't move forward," with explicit carve-outs) — a hard filter could throw away a real positive (e.g. a strong retrieval engineer currently at a consulting firm). Replaced with graduated penalties. Exception: **pure research with zero production evidence** is stated by the JD without any hedge — that one stays a hard exclude. |
| Standalone `production_score` from generic vocabulary | JD repeats "production" heavily | Hits 72% of the pool with no actual ML relevance (verified above) — would dilute rather than sharpen. Folded into `technical_score` instead, restricted to same-role co-occurrence. |
| `company_founded_year`-based honeypot heuristic | Logical-sounding date-math check | **Field doesn't exist in the schema or the live data.** Came from an early, ungrounded draft, not the actual bundle. Replaced with two heuristics verified against real records (above). |

---

## 5. Weighting philosophy

There is no hidden-label feedback loop in this competition, so weights **cannot be fitted/optimized against the actual scoring metric** — there's nothing to fit against. What the dataset *can* do is tell us the right **functional form and normalization** per signal (e.g., GitHub should be binary-then-continuous, not linear; notice period should be bucketed, not raw days). The *relative importance* between components stays anchored to what the JD states explicitly. Current draft weights (subject to revision once functions are implemented and we eyeball actual outputs on a sample):

```
Wt (technical)    ≈ 0.30
Wb (behavioral)   ≈ 0.25
Wp (product exp)  ≈ 0.15
Wa (availability) ≈ 0.10
Ws (semantic)     ≈ 0.10   ← capped on purpose, additive boost only, never a gate
confidence_multiplier capped at ~1.4x
```

---

## 6. Reasoning generation

Every component above is stored per-candidate in a `debug` dict at scoring time. Reasoning strings are generated by interpolating directly from that dict — never recomputed or guessed. This is what guarantees:
- no hallucinated skills/claims (everything quoted is a stored fact),
- rank-consistency (the reasoning and the rank trace to the same numbers),
- an easy Stage 5 defense (every ranking decision is traceable to a named, inspectable function).

---

## 7. Status / next steps

- [x] Dataset explored and key claims verified against real data (not assumed)
- [x] Architecture frozen
- [x] Honeypot heuristics identified and verified (44 candidates caught on the real dataset: 23 tenure-mismatch + 21 zero-duration-expertise)
- [x] Implemented all 5 score functions, `anti_pattern_penalty()`, `confidence_multiplier()`, `generate_reasoning()`
- [x] Ran end-to-end on the real 100k pool: ~82s, ~2.7GB peak RAM, output passes `validate_submission.py`
- [x] Built a hand-picked sanity-check eval set (Section 8) — confirms no decoy/honeypot contamination and correct penalty/carve-out behavior
- [x] Built and tested a real-embedding upgrade path (Section 9) — conclusively rejected: rewards generic AI-buzzword decoy profiles above the pool median. TF-IDF default confirmed as the more accurate choice, not just the cheaper one.
- [ ] Spot-check more of the top 100 manually beyond the 6-candidate eval set
- [ ] Write `submission_metadata.yaml`, set up sandbox link, commit history with real incremental commits (Stage 4 checks for "real iteration vs. single dump")

---

## 8. Sanity-check eval set (real candidates, hand-picked, not random)

There's no ground truth in this bundle, so we can't compute a real accuracy number. What we *can* do is hand-pick real candidates that should obviously behave a certain way, and verify the system agrees — this is also the clearest possible explainability evidence, since every row below is read straight from the same `debug` dict that drives the reasoning string.

| Candidate | Title | What it tests | Result |
|---|---|---|---|
| `CAND_0077337` | Staff Machine Learning Engineer | True positive — does the system reward a genuine all-around match? | **Rank 1 of 99,956**, score 1.0683. All 4 technical flags true (vector DB, retrieval, eval framework, production-context) + the rare exact-phrase flag. 95% response rate, active 27 days ago, confidence hit the 1.4 cap. |
| `CAND_0000031` | Recommendation Systems Engineer | Graduated penalty, not hard exclude — strong technical match with one behavioral red flag | **Rank 274** (just outside top 100), score 0.7488. All core technical flags true, but penalized 0.1 for job-hopping (avg tenure <18mo across roles). Shows the penalty pulling a strong candidate down without zeroing them out — exactly the Change #1 design from earlier. |
| `CAND_0001610` | Machine Learning Engineer | **Honeypot wearing every "right" keyword** — would a naive keyword/semantic ranker be fooled? | **Excluded before scoring.** Has the full technical signal combo a naive ranker would reward, but career history sums to 5.1 years against a stated 3.0 years of experience — internally impossible. Caught by the tenure-mismatch honeypot check regardless of how good the keywords look. |
| `CAND_0003582` | Mobile Developer | Second honeypot type | **Excluded.** "Expert" in MLflow with 0 months of use. |
| `CAND_0004989` | Project Manager | **The exact decoy** the bundle's own `sample_submission.csv` ranked #1 | **Rank 34,927 of 99,956**, score 0.2404. Zero technical-keyword matches, mediocre behavioral signals, mild stale-title penalty. Confirms our system doesn't reproduce the bundle's own documented failure mode. |
| `CAND_0000082` | Data Analyst | Carve-out validation — currently at a services-adjacent role, but with prior product-company experience | **Rank 3,489**, score 0.5041, **penalty 0.0**. Confirms the consulting penalty correctly does NOT fire when there's prior product experience anywhere in the history — per the JD's explicit hedge, not just by accident. |

All six were checked using `rank.py --explain <candidate_id>`, a flag built specifically so any of these claims can be re-verified by anyone on the team in one command, against the real data, at any time — not just trusted from this table.

---

## 9. Tested and rejected: real semantic embeddings

`semantic_score` defaults to TF-IDF cosine similarity — zero dependencies beyond scikit-learn, zero network, zero GPU, ever. We tested whether swapping in real sentence-transformer embeddings (`all-MiniLM-L6-v2`, precomputed offline via `precompute_embeddings.py`, exactly the unrestricted-compute phase the spec allows) would do better. **The result was conclusively negative — this is not a "weak signal" finding, it's an "actively rewards the wrong thing" finding.**

**Step 1 — full-pool distribution.** Across all 100,000 candidates, embedding cosine similarity to the JD ranged 0.343–0.75 with median 0.516 — a narrow, compressed band (known anisotropy in sentence embeddings: most professional-sounding English reads as "somewhat similar" to most other professional-sounding English, regardless of actual relevance).

**Step 2 — correlation with technical relevance.** Grouping by how many real technical keywords each candidate's profile contains (0/1/2/3 of: vector-db name, retrieval term, eval-framework term):

| Technical signals present | n | mean semantic score |
|---|---|---|
| 0 | 83,111 | 0.5147 |
| 1 | 9,207 | **0.4830** ← lower than 0 signals |
| 2 | 7,411 | 0.5473 |
| 3 | 271 | 0.5793 |

Non-monotonic at the low end (1 signal scores *lower* than 0), and overall correlation was 0.102 — weak, and on its own ambiguous: a weak correlation with our keyword list could mean "the embedding is finding real relevance keywords miss" (the whole point of having a semantic signal) just as easily as it could mean "the embedding is mostly noise." A correlation coefficient alone can't distinguish these.

**Step 3 — the test that actually settles it.** We pulled the 15 highest-scoring candidates *within the zero-keyword-signal group* — i.e. exactly the population a semantic signal is supposed to rescue (real talent who didn't use the JD's vocabulary). All 15 were: Operations Manager, Project Manager (×2), Civil Engineer (×3), Customer Support, Sales Executive, Marketing Manager (×2), Mechanical Engineer (×2), HR Manager (×2) — scoring 0.62–0.65, **above the pool's own median**. Reading the actual profiles confirmed why: a copy-pasted decoy template — *"I'm a marketing manager... lately I've been curious about how AI tools could augment my work... experimented with ChatGPT... for productivity and content creation"* — stamped across multiple unrelated surface titles (one candidate titled "Operations Manager" has a summary that literally still says "I'm a marketing manager," confirming this is templated decoy content, not a real profile). This is the exact decoy archetype the entire challenge is designed to filter out, and the embedding model rated it as more JD-relevant than most of the real pool. TF-IDF does not fall for this — the same kind of decoy scored 0.019 (CAND_0004989, Section 8) using TF-IDF, near the bottom of its range, because TF-IDF requires actual lexical overlap with the JD's specific technical vocabulary rather than generic "AI-adjacent" language.

**Conclusion: TF-IDF is not just the cheaper, more reproducible option here — it's the more accurate one for this dataset.** `rank.py`'s default behavior (no `--embeddings` flag) is unaffected and remains the recommended path. The `--embeddings` flag and `precompute_embeddings.py` are kept in the repo, fully documented, with a runtime warning — a tested negative result with full evidence is more valuable to show a reviewer than pretending the experiment never happened.


---

## 10. Second embedding model tested: BAAI/bge-small-en-v1.5 — also rejected

BGE models are retrieval-tuned for asymmetric query-passage matching — the theoretically correct model type for "JD vs candidate profile." Tested with correct query prefix (`"Represent this sentence for searching relevant passages: "`), using the same offline-precompute pattern.

| Metric | all-MiniLM-L6-v2 | BAAI/bge-small-en-v1.5 |
|---|---|---|
| Precompute time (CPU) | ~19 min | **~6.5 hours** |
| Score range | 0.34–0.75, std 0.042 | 0.65–0.87, std 0.024 (even narrower) |
| Group 0→1 monotonic? | ❌ No | ❌ No |
| Correlation with technical signals | 0.102 | 0.178 |
| Decoy audit | ❌ Failed | ❌ Failed |

BGE group-by-signal table:

| Signals | n | mean semantic |
|---|---|---|
| 0 | 83,111 | 0.7328 |
| 1 | 9,207 | **0.7256** ← still lower than 0 |
| 2 | 7,411 | 0.7519 |
| 3 | 271 | 0.8036 |

Decoy audit: 13 of 15 highest-scoring zero-keyword candidates were HR Manager, Content Writer, Civil/Mechanical Engineer, Project Manager, Customer Support, Sales Executive — same templates as MiniLM, now scoring 0.80–0.81 (above the 0.734 pool median). The two borderline cases (CV Engineers at Sarvam AI/Krutrim with collaborative-filtering background) are already penalised by `anti_pattern_penalty` under the CV-without-NLP-IR rule.

**Final verdict across both models:** the offline-precompute architecture is correct and compliant with the spec. The failure is embedding quality on this specific dataset — anisotropy compresses professional-text cosine similarities into a narrow high band where decoy boilerplate outscores real but plainly-worded technical profiles. TF-IDF requires actual lexical overlap with the JD's technical vocabulary, which is exactly the right discriminator on this dataset's known trap pattern. Two models, same conclusion. Submission uses TF-IDF.