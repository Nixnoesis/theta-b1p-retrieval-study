# A matched structural control for Theta’s nearest-neighbor evaluation

Hi Theta team,

I conducted a small independent exploratory study to investigate how Theta's nearest-neighbor retrieval relates to trained numerical weights and the structural conditioning described in §2.3 of the technical report.

Using Theta-200M and its released 50,000-row gallery, I evaluated six pinned checkpoints across BERT, ViT, and Whisper under three matched conditions.

| Condition | Correct `model_type` retrieval |
| --- | ---: |
| Original trained weights | 6/6 |
| Architecture-default reinitialization | 4/6 |
| Within-tensor shuffling with shared parameters preserved | 2/6 |

Tensor names, shapes, ordering, tokenization, and LAPE conditioning were held fixed.

In a post hoc comparison, all four BERT/ViT queries retained correct model-type retrieval after reinitialization, with larger same-type versus other-type cosine margins. In each case, the best same-type similarity decreased, and the best other-type similarity decreased further.

Both Whisper checkpoints lost correct retrieval under both interventions.

An independent scorer reproduced all 18 top-1 results. Float32 and float64 selected the same top-1 row for every query, and excluding gallery rows with unknown model types left all hit outcomes unchanged.

These observations are exploratory. The study used six fixed checkpoints and one seed per intervention, without a metadata-only baseline. The interventions may produce out-of-distribution numerical inputs. We could not verify whether any query checkpoint, or a related checkpoint, was represented in the gallery or training collection.

The reported 94% in §5.1 concerns domain retrieval within Theta's training collection. This pilot evaluates exact model type on a fixed six-case query cohort and leaves the sufficiency of metadata open. [Theta technical report](https://weightspacelabs.ai/theta/)

The experimental configuration, embeddings, scoring outputs, intervention implementation, and verification records have been preserved for reproducibility.

**What matched structure-only control would you recommend for estimating the incremental retrieval information provided by trained numerical weights beyond LAPE and token structure?**
