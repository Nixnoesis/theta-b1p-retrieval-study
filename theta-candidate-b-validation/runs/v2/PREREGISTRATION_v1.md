# Pre-registration — Theta Candidate B: attribution of embedding retrieval to weights vs structure

Status: **DRAFT, written before any Theta output was observed.** Freeze rule: this file is hashed
(`sha256sum PREREGISTRATION.md`) and the hash recorded in `EXECUTION_HANDOFF.md` §0 before the
confirmatory stage. Pilot results may change only the items explicitly marked *pilot-dependent*;
every such change is logged in §12 with the pilot evidence that motivated it.

Prepared 2026-12-10 against `weightspacelabs/theta` commit `7953fb4206bb00522661e397c56a4da22c9bd74d`
(= PyPI `wsl-theta==1.0.2`, verified file-identical).

---

## 1. Research question

> To what extent do Theta's reported embedding-based retrieval results (1-NN label agreement of
> pooled model embeddings) provide evidence of information extracted from **numerical trained
> weights**, beyond information available from **structural conditioning** that Theta receives
> with every model?

This asks about **attribution and evidential strength** of an evaluation. It does not ask whether
LAPE is legitimate (it is a disclosed architectural component) and does not presuppose that any
official statement is false. The report's phrase *"drawn from the weights alone"* appears in §5.1
in the sentence describing the unsupervised t-SNE map as a coarse model atlas, in a paragraph that
stresses that **no labels** were used. The most direct reading contrasts the map with label- or
description-based organisation; whether it also implies "without structural metadata" is
ambiguous. This study informs that ambiguity; it does not adjudicate intent.

## 2. Recovered official protocol (embedding retrieval)

| Component | Recovered value | Source / status |
|---|---|---|
| Checkpoint for reported numbers | Theta-1B (report §5.1); released tables for 200M / 1B / 3B | report; dataset card — VERIFIED (text) |
| Checkpoint revision | not stated | UNKNOWN |
| Extraction layer | encoder output → `fc_mean` (posterior mean); `fc_std` unused at inference | `model/sampler.py` — VERIFIED; dataset card wording "mean over all weight tokens of the posterior mean of the encoder" |
| Sampled vs mean latents | posterior mean | VERIFIED (code + card) |
| Window construction | 2048-token contiguous windows over the global token sequence, last window zero-padded | `windowing.py` — VERIFIED |
| Padding in attention | not masked (SDPA without mask) | `gpt_transformer.py` — VERIFIED |
| Window-level pooling | none; token latents concatenated | `embed.ipynb` §4 — VERIFIED |
| Model-level pooling | unweighted mean over valid (not fully masked) tokens | `embed.ipynb` §4 — VERIFIED for the notebook path; for the released table: card wording consistent, generation script UNKNOWN |
| Normalisation | L2 at retrieval time only | `embed.ipynb` §2 — VERIFIED |
| Similarity | cosine | VERIFIED |
| Query / gallery | every population row is a query; gallery = all other rows | VERIFIED |
| Self-match | excluded by index only (duplicates of self are NOT excluded) | VERIFIED |
| Tie-breaking | `torch.argmax` → first maximal index | VERIFIED |
| Dataset | 50,000 training-population models (no held-out split) | report — VERIFIED (text) |
| Labels | `domain` (6 values incl. unknown) "from each model's Hugging Face metadata"; `model_type` from HF config, `None → "unknown"` counted as a class (8,426 rows); `task_group` (4 values) — not used in reported metrics | notebook + card; assignment rule for domain / task_group UNKNOWN |
| Duplicates / families | not handled in evaluation; report says duplicate re-uploads were curated out; Issue #11 reports bit-identical rows | UNKNOWN effect |
| LAPE used | yes for every token (encoder concatenates LAPE to positional code; dropout 0.0, so no learned null exists) | `configuration.py` — VERIFIED |
| Description signal | decoder-only (AdaLN); **does not affect embeddings** | `configuration.py` — VERIFIED |
| Positional signal | sinusoids of (row, col); layer index only via LAPE | VERIFIED |
| AMP / dtype for released table | not stated (pipeline default fp32) | UNKNOWN |
| State-dict source for released table | not stated (notebook uses `transformers` class `.state_dict()`) | UNKNOWN |
| Reported metric | micro 1-NN accuracy; domain 94% (chance ≈ 40%); model_type figure not given in report text | report — VERIFIED (text) |

## 3. Formalisation

Theta's pooled embedding is a deterministic function

    z = E(W, N, S, O)

- **W** numerical values of floating, non-empty state-dict tensors;
- **N** tensor names (state-dict keys);
- **S** tensor shapes;
- **O** order of keys in the state dict.

Under the implementation these enter only through:

    tokens   = T(W, S)                (row-wise 256-chunks; S fixes chunking)
    pos      = P(S, O)                ((row, col) per token; window partition from cumulative counts in order O)
    lape_i   = L(N_i, S_i)            (text embedding of "name: {key}, shape: {shape}")
    z        = mean_valid_tokens( Enc(tokens, pos, lape; windows(S, O)) )

Consequences for what can be manipulated **without changing anything else**:

| Intervention | Exactly holds fixed | Feasible here | Note |
|---|---|---|---|
| change W (same S) | N, S, O, P, LAPE | yes (arms B, C) | the only fully isolated intervention |
| change LAPE vectors via `lape=` | W, S, O, P | yes (arms E1, E2) | in-distribution only if vectors are real LAPE vectors; E2 (zeros) is OOD |
| change N only | W, S, O, P | only through new LAPE strings → requires Qwen3-Embedding-8B | not run (cost / 8B model) |
| change S only | — | impossible | S changes token count, P, windows and the LAPE string |
| change P/O only | W, N, S, LAPE | reorder keys | belongs to Candidate C; out of scope |

So this study can attribute to **W given fixed structure** and probe sensitivity to **LAPE
role assignment given fixed W, S, P**. It cannot separate N from S inside Theta, nor isolate P.

E1 property worth stating: deranging LAPE vectors only among tensors of identical shape leaves the
token-weighted mean of LAPE vectors **exactly unchanged** (equal shapes → equal token counts). E1
therefore holds the pooled metadata summary fixed and scrambles only the alignment between weights
and roles.

## 4. Arms

| Arm | W | Structural conditioning | Tests | Main confounder |
|---|---|---|---|---|
| A | original trained | original | reference | — |
| B | architecture default re-initialisation (`cls._from_config(config)`, seeds) | original | H3, H4 (does retrieval survive loss of trained weights?) | init statistics are off-manifold relative to trained models (distribution shift) |
| C | within-tensor random permutation of values (seeds) | original | H3, H4 with per-tensor marginals preserved | destroys structure inside tensors; still OOD as a "trained" network |
| D | none (external baselines) | (i) shape multiset Jaccard, (ii) (name, shape) set Jaccard, (iii) token-weighted mean of LAPE vectors | H1 on a matched gallery | small sample; gallery ≠ official population |
| E1 | original | LAPE vectors deranged within exact-shape classes (seeds) | H3 sensitivity to name-derived role conditioning | each vector is in-distribution; combination is not |
| E2 | original | all LAPE = 0 | robustness only (exploratory) | out-of-distribution: no learned null for LAPE |
| F | other sample models with an identical structural signature | identical | natural within-signature variability (H3 scale); within-signature label discrimination (H2, exploratory) | label scarcity within signatures |

Positive/negative readings per arm are in §7.

## 5. Hypotheses and outcomes

- **H1 Structural sufficiency.** Structural metadata alone predicts a substantial share of labels.
  *Measures:* B0.3 (`model_type → domain/task_group` LOO majority mapping, NMI); B1 arm D 1-NN on the
  matched sample gallery.
- **H2 Incremental weight information.** Trained weights add label-predictive information beyond
  structure. *Measures:* retention drop A→B, A→C (with OOD caveat); within-signature 1-NN (F,
  exploratory); B0.4 conditional retrieval within model_type (with the caveat that shapes still
  differ within a type, e.g. classifier heads).
- **H3 Representation sensitivity.** Embeddings move under W- and LAPE-interventions.
  *Measures:* cosine distance to A, scaled by the population's median within-type and between-type
  distances.
- **H4 Evaluation attribution.** The reported retrieval protocol does not by itself establish how much
  performance originates from trained weights. *Primary measure below.*

**Primary outcome (two co-primary arms, Bonferroni α = 0.025 each):**

    ρ_X = (Acc_X − chance) / (Acc_A − chance),   X ∈ {B, C}

where Acc is micro 1-NN `model_type` agreement of external query embeddings against the released
**Theta-200M population table**, seed-averaged per query, and chance = mean over queries of the
population frequency of the query's label. CI: paired cluster bootstrap over model_type clusters
(2,000 resamples, percentile, 97.5%).

`model_type` is primary because it is the only label whose assignment rule is exactly reproducible
for external queries (HF `config.model_type`). Domain and task_group are **secondary** (heuristic
label mapping, documented deviation).

**Secondary:** ρ for domain / task_group; McNemar exact A vs B, A vs C; H3 distances (all arms);
D-baseline vs Theta-A on matched gallery; NN-label concentration per arm (attractor check);
B0 metrics.
**Exploratory:** E2; within-signature discrimination; duplicate-exclusion sensitivity
(`--dup-eps 1e-4`); Theta-1B replication if later authorised.

## 6. Sample, seeds, exclusions

- **Model-type selection (deterministic, uses B0 output):** from the Theta-200M population table,
  types ≠ unknown with ≥ 100 rows; pick by population count within domain: 3 text, 3 vision,
  1 audio, 1 multimodal (G = 8 clusters), skipping a type if < 8 eligible models exist.
- **Model eligibility:** `transformers` + safetensors; HF `created_at` > 2026-11-11 (population
  snapshot) so queries cannot be population rows; ≤ 100M parameters; all LAPE strings present in the
  bundled store; loads with `config.architectures[0]`.
- **Per type:** 2 pilot + 6 confirmatory models, drawn by seeded permutation (seed 20261210) of
  eligible candidates. Pilot models are never reused in confirmatory analysis.
- **Fidelity anchors:** 2–3 popular pre-snapshot models (split `anchor`), arm A only, used only for
  gate G1.
- **Seeds:** arms B, C, E1: 2 seeds each (pilot-dependent: may rise to 3 if seed variance of hits
  > 0.1 in pilot); seeds derived as `sha256(arm|repo_id|seed)`.
- **Sample size justification:** G = 8 clusters × 6 = 48 confirmatory queries ≈ 48 × 7 encodes ≈
  336 encodes, the compute ceiling of the local budget (≈ 4–9 h on M3 CPU, estimate). With
  cluster resampling the CI width is driven by between-type heterogeneity; if the pilot-projected
  97.5% CI half-width of ρ exceeds 0.25, the outcome is expected to be INCONCLUSIVE at this budget
  and the run proceeds only with explicit approval (*pilot-dependent decision, not threshold*).
- **Exclusions (logged, never silent):** missing LAPE string; load failure; key list differs
  between phases; reinitialisation key/shape mismatch (arm B dropped for that model); non-finite
  embedding; within-sample duplicate (identical signature and A-cosine ≥ 1 − 1e-6 → keep first).

## 7. Decision zones and interpretation (fixed before the pilot; not re-tuned)

Zones on the 97.5% CI of ρ_X: **STRUCTURE_SUFFICIENT** lower ≥ 0.8; **TRAINED_WEIGHTS_REQUIRED**
upper ≤ 0.2; **PARTIAL** CI inside (0.2, 0.8); otherwise **INCONCLUSIVE**.
Rationale: 0.8 means at most ~20% of above-chance retrieval would be lost when trained weights are
destroyed — the retrieval number then carries little evidence about weight learning. These are
decision thresholds chosen for interpretability, not statistical conventions.

| Result | What it supports | What it does NOT show |
|---|---|---|
| ρ_B and ρ_C STRUCTURE_SUFFICIENT | H4: reported model_type retrieval is achievable without trained weights under Theta's own encoder | that Theta ignores weights (check H3); anything about reconstruction or other capabilities |
| both TRAINED_WEIGHTS_REQUIRED, no attractor | retrieval depends on trained-weight statistics | that weights carry the label information *per se* — OOD displacement is an alternative; see C vs B and D |
| both low **and** NN labels concentrate (top-1 share ≥ 0.5) | intervened inputs fall into an off-manifold attractor | anything about attribution (robustness failure, not attribution) |
| C high, B low | per-tensor value distributions suffice; arrangement not needed | — |
| B high, C low | mixed; shuffled-trained marginals more OOD than init | treat as INCONCLUSIVE |
| PARTIAL / INCONCLUSIVE | report effect sizes; no attribution claim | — |
| D ≈ Theta-A on matched gallery | H1 in this sample | generalisation to the full population |
| E1 large distance, small retention change | embedding sensitive to role conditioning but retrieval robust | — |

Negative and inconclusive results are reported with the same prominence as positive ones.

## 8. Gates and stop conditions

- **G0 environment:** `pytest test_probes.py` passes on the execution machine.
- **G1 protocol fidelity (pilot):** at least one anchor's arm-A embedding has max cosine ≥ 0.999 to
  some population row. Fail → STOP; investigate dtype/AMP/state-dict path; do not run confirmatory.
- **G2 store isolation:** every encode record has `store_untouched = true`.
- **G3 resources:** peak RSS < 6.5 GB; total confirmatory compute ≤ 12 h. Breach → STOP, report HOLD.
- **Stop for value:** if B0 shows the released table cannot reproduce the official 1-NN within
  ±2 points (domain, 1B table), stop and report before B1.
- No upstream communication, no paid compute.

## 9. Statistical methods

Bootstrap: percentile, cluster = model_type, paired across arms. McNemar: exact binomial on seed-majority
hits. B0: iid bootstrap and component-cluster bootstrap (near-duplicate components at cosine
distance ≤ 1e-4 as pseudo-families). No p-value is used as a decision criterion except as reported
secondary information.

## 10. Confounders (and handling)

Distribution shift of B/C/E2 (attractor check, C vs B, D); duplicate / family structure in the
gallery (`--dup-eps` sensitivity; post-snapshot queries); label-rule mismatch for domain /
task_group (secondary only); state-dict path and dtype mismatch (G1); classifier-head shapes encode
task (noted for B0.4 and D); window-context effects are identical across W-arms because S and O are
fixed.

## 11. Interpretation boundaries

No claim about memorisation (Candidate A territory; not identified by this design). No claim about
lineage (Issue #11). No claim that the report is wrong. Results apply to Theta-200M; the report's
numbers are for Theta-1B.

## 12. Change log (pilot-dependent items only)

| Date | Item | Change | Pilot evidence |
|---|---|---|---|
| — | — | — | — |
