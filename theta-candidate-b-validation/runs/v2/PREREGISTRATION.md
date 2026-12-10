# Pre-registration v2 — Theta Candidate B: attribution of embedding retrieval to weights vs structure

Status: **DRAFT v2, written before any Theta output was observed.** Supersedes v1
(`PREREGISTRATION_v1.md`, sha256 `21ff300adce7d7db4518a7061888c640ff5c2a3cf6d5aeb542a0517b810851f9`,
kept unchanged). Every change from v1 is listed in §13 and in `CHANGELOG.md`.

Freeze rule: before Stage B1C (confirmatory) this file is hashed and the hash recorded in
`EXECUTION_HANDOFF.md` §0. Only items marked *pilot-dependent* may change after the pilot, each with
a §12 log entry. Constants marked *pre-specified* never change.

Upstream code: `weightspacelabs/theta` @ `7953fb4` = PyPI `wsl-theta==1.0.2` (file-identical).

---

## 1. Research question (unchanged from v1)

> To what extent do Theta's reported embedding-based retrieval results provide evidence of
> information extracted from **numerical trained weights**, beyond information available from the
> **structural conditioning** Theta receives with every model?

The question concerns attribution and evidential strength. LAPE is a disclosed component, not
presumed leakage. The report's phrase *"drawn from the weights alone"* (§5.1, in the paragraph on
the unsupervised t-SNE atlas, stressing that no labels were used) is treated as ambiguous with
respect to structural metadata; this study informs, not adjudicates, that ambiguity.

## 2. Recovered official protocol (v1 table retained; additions in bold)

See `PREREGISTRATION_v1.md` §2 for the full table. Additions:

- **1-NN semantics:** `torch.argmax` over float32 cosine → *global* lowest index among exactly equal
  similarities; self excluded by index only. v2 reproduces this exactly (collapsing bit-identical
  rows so they tie exactly; ties resolved globally, chunk-independent). Distinct vectors whose
  float32 similarities coincide are ties as well (as in torch); distinct vectors with merely close
  similarities are not. Near-ties (gap < 1e-6) are counted because they may resolve differently on
  other hardware.
- **Duplicate-aware evaluation is a separate SENSITIVITY protocol**, never reported as the official metric.

## 3. Formalisation (unchanged)

`z = E(W, N, S, O)`; only W can be changed with N, S, O, positions, windows and LAPE held exactly
fixed (arms B, C). LAPE vectors can be replaced via `lape=` (E1 in-distribution vectors; E2 zeros,
OOD). N and S cannot be separated inside Theta; P/O is Candidate C. E1 preserves the token-weighted
LAPE mean exactly.

## 4. Arms (unchanged definitions)

A original · B architecture default re-initialisation · C within-tensor value shuffle · D metadata-only
external baselines (shape multiset; (name, shape) set; token-weighted LAPE mean) · E1 LAPE
derangement within exact-shape classes · E2 zero LAPE (exploratory, OOD) · F identical-signature
groups (exploratory). **Neither B nor C removes weights**: B keeps architecture-default statistics,
C keeps each tensor's trained value multiset. Findings are therefore intervention-specific.

## 5. Estimand, outcomes, hypotheses

**Estimand (R5).** For label ℓ and arm X ∈ {B, C}:

    θ_X = (Ā_X − c̄) / (Ā_A − c̄)

where Ā_A, Ā_X, c̄ are **type-balanced** means (each selected model type weighted equally) of the
per-type mean 1-NN agreement of arm-A / arm-X query embeddings against the released Theta-200M
population table, and of chance (population frequency of the query's label). Hits are
seed-averaged per query. Pairing: a query contributes only if both A and X results exist.

**Inference scope.** Model types are fixed design strata chosen purposively (§6). Models within a
type are a seeded random draw from that type's eligible sampling frame (post-snapshot, ≤ 100M
parameters, LAPE-covered, loadable). Inference therefore targets **the selected types' eligible
frames**. It does not extend to other model types, to the 50k training population, to models
outside the eligibility rules, or to Theta-1B/3B. With 6 models per type, intervals are
approximate; they are reported as uncertainty estimates for this frame, not population guarantees.

**Primary outcome:** θ_X for ℓ = `model_type`, arms B and C (co-primary; α = 0.025 each).
**Reported for every arm:** Acc_A, Acc_X, chance, Δ_A = Acc_A − chance, Δ_X = Acc_X − Acc_A, θ_X,
their CIs, per-type values, leave-one-type-out θ, count of bootstrap replicates with non-positive
denominator, coverage and unmatched queries, OOD indicators, permitted claim.
**Secondary:** domain, task_group (heuristic labels); McNemar; H3 distances vs natural
within-type variability; D vs Theta-A on the matched sample gallery; NN-label concentration.
**Exploratory:** E2; within-signature discrimination; `--dup-eps 1e-4` sensitivity.

Hypotheses H1–H4 as in v1 §5.

## 6. Sample, seeds, exclusions (v1 rules retained; additions)

- Types: from B0's Theta-200M class counts, types ≠ unknown with ≥ 100 rows; 3 text, 3 vision,
  1 audio, 1 multimodal (G = 8), skipping types with < 8 eligible models.
- Per type: 2 pilot + 6 confirmatory (seeded draw, seed 20261210; candidates sorted by repo id first).
- Anchors (split `anchor`, arm A only) and mismatched references for G1 (§8).
- Micro-pilot: 1 small eligible model (split `micro`) + optionally 1 small anchor.
- Seeds: B, C, E1 two each (pilot-dependent: may rise to 3 if pilot seed variance of hits > 0.1).
- Exclusions as v1, plus: `config.model_type` ≠ sampled type; revision not a 40-hex sha.
- **Coverage rules (pre-specified):** a type contributes to an arm only with ≥ 3 paired queries;
  an arm is classified only if ≥ 6 of 8 types contribute, else `ARM_COVERAGE_INSUFFICIENT`.

## 7. Interpretation

### 7.1 Baseline-adequacy gate (R2; pre-specified)

θ is interpreted only if all hold (CIs from the stratified bootstrap, α = 0.025):

1. **Resolvably positive denominator:** lower CI bound of Δ_A > 0.
2. **Comparable phenomenon:** lower CI bound of Δ_A ≥ λ·Δ_ref with **λ = 0.5**, where Δ_ref =
   (official 1-NN accuracy − LOO label-frequency baseline) for the same label and backbone, taken
   from **Stage B0** on the released table.
3. **Denominator precision:** CI half-width of Δ_A ≤ 0.5 · Δ_A.

Otherwise the outcome is `BASELINE_INADEQUATE_FOR_ATTRIBUTION` (or `UNCLASSIFIED` if B0 is missing).

Justification. A ratio's relative error is at least its denominator's relative error, so (3)
bounds θ's imprecision from the denominator to ±50%. (1)–(2) tie adequacy to the phenomenon being
explained: the attribution question concerns the reported retrieval signal, so the external-query
setting must reproduce at least half of the above-chance signal observed in the official setting.
λ = 0.5 is a judgement, not a statistical law; gate outcomes at λ = 0.25 and 0.75 are reported as
sensitivity. Δ_ref comes from B0 (released data), never from B1 outcomes, so the rule is fixed
before any Theta result. G's counterexample (chance 0.25, Acc_A = Acc_X = 0.26) fails (2) for any
Δ_ref > 0.02 and fails (3).

Bootstrap replicates with Δ_A* ≤ 0 are **counted and kept**: θ* is undefined there and enters the
percentile CI as −∞ for the lower bound and +∞ for the upper bound (conservative widening).

### 7.2 Outcome vocabulary (R4; renamed from v1)

On the 97.5% CI of θ_X, only after the gate passes: `HIGH_RETENTION` (lower ≥ 0.8) ·
`RETRIEVAL_SENSITIVE` (upper ≤ 0.2) · `PARTIAL_RETENTION` (inside (0.2, 0.8)) · `INCONCLUSIVE`.
Each is an **intervention-specific** finding (e.g. "high retention under default re-initialisation").
If any leave-one-type-out θ falls outside the zone, the classification is reported as not robust to
dropping that type.

### 7.3 Permitted claims (R4; enforced in code by `permitted_claim`)

| Outcome | Strongest permitted statement | Not permitted |
|---|---|---|
| HIGH_RETENTION under X | above-chance model_type agreement was largely retained under X in this frame; retrieval does not require the specific trained values under X | "metadata alone suffices"; "Theta ignores weights" |
| RETRIEVAL_SENSITIVE to X | retrieval was sensitive to X | "trained weights carry label information beyond structure" (OOD displacement is an alternative) |
| PARTIAL / INCONCLUSIVE | effect sizes only | any attribution |
| BASELINE_INADEQUATE / COVERAGE_INSUFFICIENT / UNCLASSIFIED | none | any attribution |

Combined reading across arms (only when both gates pass): HIGH under B **and** C plus D ≈ Theta-A
on the matched gallery is the strongest support for H4; it still does not show metadata
sufficiency inside Theta. Low retention under both with OOD indicators is a robustness observation.

### 7.4 OOD indicators (R4; descriptive, none is a detector)

Relative to arm-A embeddings of the same real models and the population: (i) raw-norm outside the
population's 0.5–99.5% range for > 50% of arm embeddings; (ii) median max-cosine to the population
below the 5th percentile of arm A's; (iii) NN-label attractor (top-1 predicted-label share ≥ 0.5
while arm A's < 0.5). Any indicator attaches a caveat to the permitted claim. Absence of indicators
does not establish that the intervened inputs are in distribution.

## 8. Gates and stop conditions

- **G0 environment:** `pytest -rs test_probes.py`: 0 failed, 0 skipped.
- **B0 value check:** Theta-1B domain official 1-NN within ±2 points of the reported 94%; else stop.
- **B1μ micro-pilot gate (R7):** on the real checkpoint, one small model, arms A/B/C × 1 seed,
  batch size 1, CPU: checkpoint revision enforced; 216M parameters loaded; LAPE coverage; B keys/
  shapes/dtypes equal and > 50% values changed; C per-tensor multisets preserved; finite 128-d
  embeddings; repeated A bitwise identical; independent pooling route agrees (< 1e-5); LAPE store
  untouched; peak RSS < 6.5 GB; swap growth < 1 GB; macOS free-memory ≥ 10%. Output: measured
  s/window and a cost projection. **STOP FOR REVIEW** after B0 + B1μ.
- **G1 protocol fidelity (R3), assessed in the pilot:**
  1. *Implementation sanity* — finite/shape, determinism, independent pooling agreement, store untouched.
  2. *Numerical compatibility* — arm-A embeddings lie in the population's range (median raw norm in
     the 0.5–99.5% range; median max-cosine ≥ 1st percentile of the population's own 1-NN cosines).
  3. *Protocol support* — ≥ 2 anchors whose (1 − max-cosine) is ≤ 0.1 × the smallest (1 − max-cosine)
     among ≥ 2 post-snapshot references of the same model_type (references cannot be population rows).
  4. *Identity of a population row* — **not verifiable** (no model ids); never claimed.
  Statuses: `FAIL_IMPLEMENTATION_SANITY` / `PROTOCOL_INCOMPATIBLE` → STOP;
  `NUMERICALLY_COMPATIBLE_PROTOCOL_NOT_FULLY_VERIFIED` → continue, every claim carries the caveat;
  `PROTOCOL_COMPATIBILITY_SUPPORTED_IDENTITY_UNVERIFIED` → continue.
  The factor 0.1 encodes "an order of magnitude closer than the nearest distinct same-type model";
  it is a heuristic, stated as such.
- **Resource gate:** B1P and B1C each require explicit approval of a compute budget based on the
  micro-pilot projection. If the projection exceeds the approved budget → `HOLD — RESOURCE`. Options
  that change the design (lower parameter cap → different sampling frame; E1 demoted to
  exploratory; fewer seeds) require approval and a §12 entry; the confirmatory sample size and the
  §7 rules are never reduced silently.
- No upstream communication, no paid compute.

## 9. Statistical methods

Primary CI: stratified paired bootstrap (resample queries within each type, B = 2000, percentile,
conservative handling of undefined replicates). Descriptive: type-cluster bootstrap (heterogeneity
across the selected types), leave-one-type-out θ, per-type table. McNemar exact on seed-majority
hits (secondary). B0: iid and near-duplicate-component bootstrap.

## 10. Confounders

As v1 §10, plus: float32 near-ties in the official protocol (reported); fidelity status attached to
every claim.

## 11. Interpretation boundaries

No memorisation claim; no lineage or identity claim (Issue #11); no defect claim; Theta-200M only;
no third-party endorsement implied by any independent write-up.

## 12. Change log (pilot-dependent items only)

| Date | Item | Change | Pilot evidence |
|---|---|---|---|
| — | — | — | — |

## 13. Revisions from v1

| Item | v1 | v2 | Reason |
|---|---|---|---|
| 1-NN | argpartition top-k then tie-break | exact global lowest-index | R1 counterexample |
| Primary CI | cluster bootstrap over 8 types | stratified within-type bootstrap; type-cluster descriptive | R5 sampling design |
| Estimator | query-weighted | type-balanced | unequal availability (R5) |
| Ratio interpretation | zones only | baseline-adequacy gate first; Δ reported | R2 counterexample |
| Undefined bootstrap replicates | dropped (NaN filtered) | kept, conservative widening | R2 |
| Outcome labels | STRUCTURE_SUFFICIENT / TRAINED_WEIGHTS_REQUIRED | HIGH_RETENTION / RETRIEVAL_SENSITIVE (intervention-specific) + permitted claims | R4 |
| OOD | attractor only | three descriptive indicators | R4 |
| G1 | one anchor ≥ 0.999 | four-level fidelity with explicit non-verifiability of identity | R3 |
| Revisions | recorded | enforced (manifest, snapshot-path check, config-hash sidecars) | R6 |
| Stages | B0 → pilot → confirmatory | B0 → B1μ → STOP → B1P → B1C → B2 | R7 |
| Batch size | 2 | 1 | R7 |
