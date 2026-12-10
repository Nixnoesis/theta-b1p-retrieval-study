# Theta B1P: Numerical interventions and structural conditioning in Theta-200M retrieval

**Yuxuan Zhang, Independent Researcher ([ORCID](https://orcid.org/0009-0000-8371-1964) · [Nixnoesis](https://github.com/Nixnoesis))**

## Research question

How much does Theta retrieval reflect the numerical values of trained weights when the encoder also receives structured information about tensors? Candidate B posed an attribution question. B1P evaluates a narrower observable contrast: whether fixed-gallery retrieval changes under two numerical interventions with the structural conditions held fixed. [Candidate B preregistration](theta-candidate-b-validation/runs/v2/PREREGISTRATION.md) · [Six-case design](theta-exploratory-preflight/evidence/freeze/PREREGISTRATION_AMENDMENT_PROPOSAL.md)

The Theta technical report describes a 50,000-model, Theta-1B embedding atlas with no class labels used for embedding or t-SNE, and reports 94% same-domain nearest-neighbor retrieval within the training collection. It also defines a distinct model-family metric based on `model_type`. Its method conditions the encoder and decoder on positions and LAPE, an embedding of each tensor's name and shape. B1P uses six fixed queries, Theta-200M and exact `model_type` retrieval. The two evaluations answer different questions. [Theta technical report, §§2.1, 2.3 and 5.1](https://weightspacelabs.ai/theta/)

## Design and method

Each pinned checkpoint was evaluated in three matched arms. A uses the original training checkpoint. B regenerates the state dict from the same architecture configuration with its default initializer and one pinned per-repository seed. C-Tied permutes values within each floating tensor while preserving its multiset. An exact shared-parameter group is shuffled once and assigned the same resulting storage. Both Whisper decoder groups passed the sharing checks. C-Tied differs from a joint, function-preserving permutation of hidden units.

Across arms, tensor names, shapes, dtypes, order, tokenization, positions, windowing, masks and LAPE inputs are fixed. The CPU float32 route uses frozen Theta-200M, batch size one, 2,048-token attention windows, deterministic settings, posterior means and pooling of valid token latents into one 128-dimensional vector. The completed cohort contains **18 encodes and 2,400 windows**. Final scoring began after all experimental outputs were sealed. [Frozen configuration](theta-c-tied/authorized_pilot_20261210/FROZEN_CONFIG.json) · [C-Tied amendment](theta-c-tied/INTERVENTION_AMENDMENT.md) · [Stage order](provenance/sealed-stage-order.json)

The endpoint is same-known-`model_type` agreement at rank 1 against the released 50,000-row Theta-200M gallery. Normalize both vectors before cosine scoring. The original row position breaks exact ties in ascending order. Float64 is primary, with float32 and known-only sensitivity. The full-gallery category margin is the best same-type cosine minus the best cosine of a different or unknown type. The primary paired contrasts are B−A and C-Tied−A hit differences, summarized with equal weight per fixed stratum. [Archived retrieval and sensitivity](darwin-runtime-3135/golden-amended/score.sealed/retrieval.json)

## Results

![Paired exact-model-type hits and winner rows for the six checkpoints](scientific-review/paired-outcomes.png)

| Fixed stratum | A hits | B hits | C-Tied hits | Gallery prevalence |
| --- | ---: | ---: | ---: | ---: |
| BERT | 2/2 | 2/2 | 1/2 | 2,853/50,000 |
| ViT | 2/2 | 2/2 | 1/2 | 3,947/50,000 |
| Whisper | 2/2 | 0/2 | 0/2 | 1,903/50,000 |
| **Total** | **6/6** | **4/6** | **2/6** | |

The equal-stratum paired hit differences are **−1/3 for B−A** and **−2/3 for C-Tied−A**. Both Whisper queries lost hits under B and C-Tied. For each of the six checkpoints, the three arms selected three distinct nearest gallery rows. The two BERT queries and one Whisper query shared the same B winner, a `bert` row. Both ViT queries shared another B winner, labeled `vit`.

![Full category margins and near-zero detail for the fixed six-query cohort](scientific-review/paired-margins.png)

| Checkpoint | A margin | B margin | C-Tied margin | B−A margin | C-Tied−A margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dhrubog/approval-gate-classifier | +0.00261300 | +0.02840605 | +0.00941179 | +0.02579305 | +0.00679878 |
| zenvex-hf/semantic-chunk-boundary-bert | +0.00007552 | +0.01353210 | −0.00409417 | +0.01345658 | −0.00416969 |
| smrzn/gesture-music-vit-base | +0.00008329 | +0.01493680 | −0.00004453 | +0.01485351 | −0.00012783 |
| ezejiemmanuel/vit-retina-multidisease-odir5k-384 | +0.00010578 | +0.01333266 | +0.00024423 | +0.01322688 | +0.00013845 |
| tchamna/whisper-tiny-nufi-checkpoint-10956 | +0.00443462 | −0.05985641 | −0.06966918 | −0.06429103 | −0.07410381 |
| turaco-research/turaco-asr-wes-base | +0.00959019 | −0.00941146 | −0.00713638 | −0.01900165 | −0.01672658 |

**Post hoc observation.** The four BERT/ViT B queries retained their correct top-1 label and their category margins increased by **0.01323–0.02579**. Their best same-type similarities all fell by **0.00186–0.00618**. Their best other-type similarities fell further, by **0.01611–0.02765**. A widening margin here accompanies a lower same-type peak. Margin ratios with near-zero A denominators are unstable, so additive differences are emphasized. [All independent scores, paired differences and example ratios](scientific-review/independent-scores.json)

The original independent verification recomputed all 36 float64/float32 score arrays, and matched the primary and known-only ranking records for all 18 arms. Float32 and float64 agreed on every top-1. Removing 8,426 unknown-label gallery rows left all hit outcomes and top-1 identities unchanged. Two ViT A category margins widened and one Whisper C-Tied top-ten list changed below rank 1. The smallest primary top-1/top-2 gap was approximately 1.88 × 10⁻⁶. The public verifier can recompute a subset immediately after gallery acquisition and all 18 with reader-supplied excluded vectors. [Independent verification](scientific-review/INDEPENDENT_RESULT_VERIFICATION.md) · [Run the verifier](REPRODUCTION.md)

## Interpretation and limitations

Changing numerical values while holding the recorded structural inputs fixed changed retrieval neighborhoods. Some family-level hits persisted under B. This supports sensitivity and partial retention **under these interventions in these six cases**. It does not estimate an independent contribution attributable to names, shapes, ordering, token structure or LAPE. All arms receive numerical inputs. B carries architecture-specific initialization distributions and C-Tied retains each tensor's empirical value distribution. Both may move inputs outside the distribution of trained checkpoints. Lineage, local gallery coverage and class frequencies remain plausible alternative explanations.

The cohort is fixed at two checkpoints per architecture, and there is one intervention draw per checkpoint per arm. Gallery membership and training-set overlap for these queries or related checkpoints remain unverified. Released row IDs do not identify source repositories and revisions. No population inference, significance claim, or leakage inference follows. Metadata sufficiency, necessity of trained numerical weights in general, causal architecture effects and the attribution of the official 94% domain result remain open.

The original AMD-to-Darwin bitwise run remains recorded as HOLD. A post-calibration, pre-experimental amendment set cross-platform ceilings at max absolute error 1e-6 and relative L2 1e-5 while retaining exact agreement between independent Darwin runs. Two fresh Darwin processes matched bitwise, and the single non-experimental golden query passed the AMD comparison and fixed-gallery stability check. This does not establish equivalence across the six experimental checkpoints or their interventions. [Numerical amendment](darwin_v1/NUMERICAL_AMENDMENT.md) · [Provenance](PROVENANCE.md)

## Reproduction and maintainer question

The bundle supports offline inspection. With the exact gallery and authorized query vectors, the independent verifier recomputes similarities, identities and paired geometry. The original intervention code and pinned environment support a future local regeneration under applicable input terms. [Acquisition and reproduction](REPRODUCTION.md)

For §5.1, what matched structure-only control would best estimate the incremental nearest-neighbor retrieval information from trained numerical weights beyond LAPE and token structure? [Upstream discussion text](scientific-review/UPSTREAM_DISCUSSION_DRAFT.md)
