# Theta B1P Darwin numerical amendment

Nix authorized this post-calibration, pre-experimental protocol amendment on 2026-12-10. No experimental outcomes had been observed. The previous Darwin run remains HOLD under its original AMD bitwise rule. Its output, receipt and logs remain in `darwin-runtime-3135/golden-attempt`. The frozen configuration and its SHA-256 remain authoritative for experiment scope, scoring, runtime controls and assets.

- Run two new independent Darwin golden processes on the admitted runtime. Require byte-identical float32 embeddings, finite values, shape 128, the frozen attention backend and the AMD fixture's window, token and structural metadata.
- Against the frozen AMD reference, require max absolute error ≤ 1e-6 and relative L2 error ≤ 1e-5. These are exploratory ceilings authorized after the calibration result and before experimentation. PyTorch documents platform-dependent numerical differences at https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html.
- Use the frozen gallery and scorer's cosine normalization, label mapping and original-row tie break. Compare top-1 identity and label. Require reference top-1 margin > 2 × normalized-query L2 distance plus scoring arithmetic allowance. Record both precisions, margins and changes among leading ranks.
- This fixture cannot establish numerical equivalence for each experimental checkpoint. Historical experimental embeddings remain historical and are excluded from the new run.
- Keep the already-authorized overall deadline and maintain the earlier fixed supervised cutoff. Score the new cohort only after all 18 new embeddings are sealed.
