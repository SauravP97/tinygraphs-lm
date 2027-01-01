# TinyGraphs LM · Shortest-distance baseline

**The 2.67M-parameter Transformer achieved 12.5% exact accuracy on validation, equal to uniform guessing.** It answered every seven-hop question correctly and missed every other class. Its loss closely matched what a predictor could achieve without reading the graph.

[Training notebook](https://github.com/SauravP97/tinygraphs-lm/blob/main/train.ipynb) · [Run metrics](https://github.com/SauravP97/tinygraphs-lm/blob/main/tinygraphs-hf-i_xuy0yq/metrics.json) · Run `tinygraphs-hf-i_xuy0yq`

## Experiment

Given a directed, unweighted graph and a source–target pair, the model predicts the shortest distance. For a distance of three, it generates `HOP HOP HOP EOS`. If no path exists, it generates `UNREACHABLE EOS`. Training applies loss only to the answer, including `EOS`. Evaluation uses greedy generation from the prompt alone.

| Setting | Value |
|---|---|
| Model | Randomly initialized Llama-style decoder, 2,673,216 parameters |
| Architecture | 6 layers, 6 heads, hidden width 192, feed-forward width 512 |
| Vocabulary / context | 86 tokens / 320 positions |
| Data | 896,000 training queries; 2,000 validation queries |
| Optimization | AdamW, peak learning rate 0.0006, 5% warmup, cosine decay |
| Training | 1 epoch, batch size 128, 7,000 updates, seed 17 |
| Runtime | Apple MPS, 1 h 17 min 28 s |
| Best checkpoint | Step 7,000, selected by validation loss |

## Validation results

| Predictor | Exact accuracy |
|---|---:|
| Uniform random guess across eight classes (expected) | 12.5% |
| Trained Transformer | **12.5%** |
| Two-hop search, otherwise predict unreachable | 37.5% |

The two-hop rule gets three classes right: one hop, two hops, and unreachable. The Transformer produced no malformed answers, but its correct predictions came from a single class.

| True distance | Exact accuracy |
|---|---:|
| 1–6 hops | 0% for each distance |
| 7 hops | 100% |
| Unreachable | 0% |

These figures are **accuracy by true class**, not prediction frequencies. They are consistent with a model that always predicts seven hops, but the report does not record what it predicted on incorrect examples. A prediction histogram or confusion matrix would distinguish those cases.

## Why a loss of 0.44968 matters

A model can learn the answer format and when to stop emitting `HOP` without using the edges. Consider a predictor that assigns equal probability to each of the eight possible answers. Its negative log-likelihood per complete answer is `ln(8)` nats.

Including `EOS`, the seven reachable answers have lengths 2 through 8. The unreachable answer has length 2. The mean is 37/8, or 4.625 supervised tokens per answer.

| Answer-token loss | Nats per token |
|---|---:|
| Graph-blind reference: `ln(8) / 4.625` | 0.449609 |
| Best observed validation loss | 0.449680 |
| Difference | +0.000071 |

This is a theoretical reference for the balanced dataset, not a separately trained model. The near match and chance-level accuracy give **no evidence of useful graph reasoning on validation**. They do not prove that the model ignored every edge or that the architecture cannot learn the task.

## Evaluation gap

The published report contains only `valid`. Training and validation use the nested `tg2-17-50000000-2000/tokenized/` directory, while the test loop looks for bare split names under `DATA` and silently skips missing files. **Generalization to larger graphs and paths of 8–15 hops remains unmeasured.**

Point `DATA` at the directory containing all tokenized splits, use bare split names consistently, and fail if any expected test split is missing. Rerun evaluation on the saved checkpoint before retraining.

## Next experiments

1. **Diagnose the existing checkpoint.** Save a confusion matrix and compare answer probabilities before and after replacing each graph's edges while keeping the query fixed.
2. **Check that the training pipeline can memorize 256 examples.** Then test a balanced one-hop versus two-hop task on unseen graphs.
3. **Isolate the answer encoding.** Compare repeated `HOP` tokens with one categorical token per distance on the same 1–7-hop split. A fixed eight-class output cannot test extrapolation to unseen distances.
4. **Test a curriculum before scaling up.** Introduce longer paths gradually and compare against the original training order at the same token budget.
