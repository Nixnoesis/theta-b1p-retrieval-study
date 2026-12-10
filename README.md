# Theta B1P

**A six-checkpoint exploratory study of trained weights and structural conditioning in Theta-200M retrieval.**

Yuxuan Zhang, Independent Researcher ([ORCID](https://orcid.org/0009-0000-8371-1964) · [Nixnoesis](https://github.com/Nixnoesis)) conducted and directed this independent study. The artifact records a frozen six-checkpoint pilot, its 18 encodes and 2,400 windows, the numerical compatibility amendment, and an independent scoring implementation.

A, B and C-Tied yielded **6/6, 4/6 and 2/6** exact-model-type top-1 hits. Reinitialization retained four BERT/ViT hits. In those four cases the category margin increased by **0.01323–0.02579**, a post hoc observation. The best same-type cosine decreased in each case, with a larger decrease for the best other-type cosine. Both Whisper checkpoints missed under both interventions.

| Read or reproduce | Where |
| --- | --- |
| Design, results and interpretation | [RESEARCH_REPORT.md](RESEARCH_REPORT.md) |
| Input acquisition, checksum and verification commands | [REPRODUCTION.md](REPRODUCTION.md) |
| Preregistration, amendments and retained failed gates | [PROVENANCE.md](PROVENANCE.md) |
| Source licenses, output exclusions and attribution | [LICENSING.md](LICENSING.md) |
| Citation | [CITATION.cff](CITATION.cff) |

The package contains 12 of the 18 sealed raw embeddings, receipts for all 18, complete reported ranking diagnostics and an independent verifier. Two checkpoints account for the six excluded vectors. The external acquisition manifest pins model, preprocessing and gallery files by immutable revision and SHA-256. Full-precision raw score arrays are also excluded. The verification command reports exactly which vectors it checks. [Acquisition manifest](ASSET_ACQUISITION_MANIFEST.csv) · [Vector receipts](darwin-runtime-3135/golden-amended/experimental.sealed/payload)

This artifact reports a fixed-cohort experiment on the released Theta-200M gallery. It does not determine metadata sufficiency, training-set overlap or a population-level architecture effect. [Full limitations](RESEARCH_REPORT.md#interpretation-and-limitations)

## Attribution

Research question, study authorization and scientific interpretation are attributable to Yuxuan Zhang (Nixnoesis). AI-assisted work included source inspection, drafting, implementation, execution supervision and preparation of the verification and release materials. A separate verification pass checked the execution evidence. AI tools are not authors. Theta, its model and gallery are from Weight Space Labs and collaborators. [Technical report](https://weightspacelabs.ai/theta/) · [Theta repository](https://github.com/weightspacelabs/theta)
