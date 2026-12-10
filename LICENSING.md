# Rights and third-party attribution

## Research materials

Yuxuan Zhang, Independent Researcher ([ORCID](https://orcid.org/0009-0000-8371-1964) · [Nixnoesis](https://github.com/Nixnoesis)) is the research author and grants the following licenses to the extent of the rights held.

| Original material | License |
| --- | --- |
| Study implementation and verification Python files in `theta-c-tied/`, `theta-candidate-b-validation/runs/v2/`, `theta-exploratory-preflight/`, `theta-frame-revision/safeguards/`, `scripts/` and `scientific-review/` | [MIT](LICENSE-ORIGINAL-MIT.txt) |
| Original prose in the research, reproduction, provenance, protocol and review Markdown files, and the two original paired-result figures | [CC BY 4.0](LICENSE-ORIGINAL-CC-BY-4.0.txt). Credit Yuxuan Zhang (Nixnoesis) and cite the release version. |

Existing third-party material, quotations, marks, external assets and raw or derived data retain their own terms. These grants apply to original software, prose and figures only.

## Fixed inputs and output disposition

The license labels below were read at the exact manifest revisions. The four Apache-2.0 query sources supply the 12 raw experimental embeddings in this package. These are Theta-encoded and pooled 128-dimensional outputs of the trained, default-reinitialized or shuffled source architectures. Source terms and attribution are carried forward here conservatively without resolving whether each vector independently qualifies as an adaptation. The four pinned repositories listed no standalone LICENSE or NOTICE file in their revision inventories. The Apache text is supplied in this package. [Apache-2.0 text](LICENSE-APACHE-2.0.txt)

| Source and exact revision | Declared license | Public experimental vectors |
| --- | --- | --- |
| [Dhrubog/approval-gate-classifier](https://huggingface.co/Dhrubog/approval-gate-classifier/tree/8b7ccafcbac3949ed45445d4dca6357b25f9907a) | Apache-2.0 | `00_{A,B,C-Tied}.npy`, included |
| [zenvex-hf/semantic-chunk-boundary-bert](https://huggingface.co/zenvex-hf/semantic-chunk-boundary-bert/tree/2cf28284e53d20a696ce4111f368d312fef5399b) | Apache-2.0 | `01_{A,B,C-Tied}.npy`, included |
| [smrzn/gesture-music-vit-base](https://huggingface.co/smrzn/gesture-music-vit-base/tree/239096382b83d8ca40c8a92d16a8a5e94a1632d9) | CC BY-SA 4.0 | `02_{A,B,C-Tied}.npy`, withheld pending assessment of adaptation and ShareAlike obligations |
| [ezejiemmanuel/vit-retina-multidisease-odir5k-384](https://huggingface.co/ezejiemmanuel/vit-retina-multidisease-odir5k-384/tree/f0e2a2edeafb9da99210618e76c4950e8654fdbb) | Apache-2.0 | `03_{A,B,C-Tied}.npy`, included |
| [tchamna/whisper-tiny-nufi-checkpoint-10956](https://huggingface.co/tchamna/whisper-tiny-nufi-checkpoint-10956/tree/1399b05c8254636115f77e9d9c6e7b204c2c8bbe) | No verified grant at the pinned revision | `04_{A,B,C-Tied}.npy`, withheld |
| [turaco-research/turaco-asr-wes-base](https://huggingface.co/turaco-research/turaco-asr-wes-base/tree/23d444a7e1f47e3470616c59b6dbf0cb1ccc88e8) | Apache-2.0 | `05_{A,B,C-Tied}.npy`, included |

The public version contains the numerical study conclusions and the non-vector receipts for the six withheld arms. It excludes the full raw score arrays, which can reveal substantial query-vector information when joined with the public gallery. It also excludes model checkpoints, LAPE data, the gallery, upstream wheel contents, golden vectors, the historical AMD vector, and the derived golden structure file. Availability of a download is separate from permission to redistribute or otherwise use it. Regeneration is subject to applicable source rights, especially for the license-unknown Whisper checkpoint. [Acquisition and regeneration](REPRODUCTION.md) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

The published base-model metadata for the included sources links approval-gate-classifier to [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0), semantic-chunk-boundary-bert to [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT), and retina to [vit-base-patch16-384](https://huggingface.co/google/vit-base-patch16-384) (Apache-2.0). These links identify declared bases, with no exact parent revision established. The pinned Wes card supplies no base-model field. The pinned Nufi revision's reference to Whisper Tiny does not itself grant rights to redistribute that fine-tuned checkpoint or its derived output.

Weight Space Labs and collaborators are credited for the [Theta code](https://github.com/weightspacelabs/theta), [Theta-200M](https://huggingface.co/weightspacelabs/theta-200M/tree/1ca50ef01360affdefa2f704371f9d51ba7291d8), and the [50,000-row gallery](https://huggingface.co/datasets/weightspacelabs/theta-embeddings/tree/63b277bd5efa1ccb8f87e362c76e59667d74b70d). The GitHub repository license and both pinned Hugging Face records identify MIT. The pinned code's [MIT notice](LICENSE-THETA-MIT.txt) accompanies this research. External Python dependencies retain their own terms. The optional calibration input from [spatialgeography](https://huggingface.co/spatialgeography/bert-tiny-sst2-sentiment-demo/tree/17880ce23e14f356569bf67045e4def927630b89) declares Apache-2.0. No upstream contributor is listed as an author of this independent research.
