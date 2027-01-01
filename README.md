# TinyGraphs LM

**Can a small language model trained on paths of up to 7 hops predict distances of 8–15 hops?**

TinyGraphs LM trains decoder-only Transformers from scratch to predict the shortest distance between two nodes in a directed, unweighted graph. The benchmark separates three challenges: more nodes, longer paths, and unfamiliar graph structures.

The model receives a shuffled list of directed edges and a source–target query. It predicts a distance, not the path itself. Breadth-first search (BFS) supplies the training labels; the model does not call a graph algorithm at inference time.

## One graph, two questions

```mermaid
graph LR
    A((4)) --> B((6)) --> C((9))
    A --> D((8)) --> E((2)) --> C
```

| Query | Correct completion | Why |
|---|---|---|
| `4 → 9` | `HOP HOP EOS` | `4 → 6 → 9` is shorter than `4 → 8 → 2 → 9`. |
| `9 → 4` | `UNREACHABLE EOS` | No edge leaves node 9. |

The model emits one `HOP` per edge. It can express an unseen distance without a new class or token. Whether it learns when to stop is the experiment.

## Quick start

### 1. Generate and verify a small dataset

Run from the repository root with Python 3.10+. The dataset tools use only the standard library.

```bash
python generate.py
python verify.py tg2-17-50000-160
```

This creates 896 training questions and 160 questions per evaluation split. The verifier independently checks every distance by following incoming edges from the target. It also checks class balance, sequence lengths, token counts, and overlap between splits. The generator refuses to overwrite an existing directory.

### 2. Train a baseline

Use a Jupyter kernel with PyTorch 2.6+, Transformers with the `eval_strategy` API, Datasets, Accelerate, and Safetensors. For the plain PyTorch notebook, only PyTorch and NumPy are needed in addition to Jupyter.

Open [TinyGraphs_HF.ipynb](TinyGraphs_HF.ipynb). In the first code cell, **replace** the `DATA` and `SMOKE` assignments with:

```python
DATA = Path('tg2-17-50000-160')
SMOKE = True
```

Run all cells. This checks eight optimizer updates and validation on a small subset; it skips the test sets. No Hub login, pretrained weights, or external text tokenizer are required.

### 3. Run the full experiment

```bash
python generate.py --train-tokens 50000000 --eval-rows 2000 --seed 17
python verify.py tg2-17-50000000-2000
```

Restart the kernel, set `DATA = Path('tg2-17-50000000-2000')` and `SMOKE = False`, then run all cells on one GPU. Both notebooks read raw or tokenized JSONL. They prefer tokenized files when both exist, so keep files from different runs separate.

| Notebook | Model | Parameters | Local outputs |
|---|---|---:|---|
| [Hugging Face](TinyGraphs_HF.ipynb) | Llama-style decoder, RMSNorm, SwiGLU | 2,673,216 | `tinygraphs-hf-*/best_model/`, `history.json`, `metrics.json` |
| [PyTorch](TinyGraphs_SLM.ipynb) | Custom decoder, LayerNorm, GELU | 2,675,712 | `tinygraphs-run-*/best.pt`, `history.json`, `results.json` |

Both models use six layers, six attention heads, a hidden width of 192, rotary positions, tied embeddings, and a 320-token context. They differ in architecture and training settings, so a score difference cannot be attributed to the library alone.

## TinyGraphs V2

The training set contains **112,000 graphs and 896,000 questions**. Each graph contributes one question per distance from 1 through 7 and one unreachable pair. Each class therefore has 112,000 examples. One pass covers **50 million next-token positions**, of which **4,144,000** contribute to answer-only loss, including EOS. The model sees the prompt, but prompt and padding positions do not contribute to the loss.

| Split | Nodes | Finite distances | What changes? |
|---|---:|---:|---|
| `train`, `valid`, `test` | 10–20 | 1–7 | New graphs at familiar sizes |
| `test_21_40`, `test_41_80` | 21–40, 41–80 | 1–7 | Graph size |
| `test_long_17_20` | 17–20 | 1–15 | Longer paths within the training size range |
| `test_long_21_40`, `test_long_41_80` | 21–40, 41–80 | 1–15 | Both size and path length |
| `test_chain`, `test_tree`, `test_grid` | Varies by family | 1–15 | Directed chains, branching trees, and rectangular grids |

Each validation or test split contains 2,000 questions in the full run. All include an equally represented `unreachable` class. The long splits include short paths too; **report 8–15-hop accuracy separately**.

### Data format

A row for the example above looks like this:

```json
{"nodes":[2,4,6,8,9],"edges":[[6,9],[4,8],[2,9],[4,6],[8,2]],"source":4,"target":9,"shortest_distance":2}
```

`[u,v]` means `u → v`. An unreachable distance is JSON `null`. The [codec](tokens.py) uses 86 IDs: nodes `0–79`, `GRAPH=80`, `QUERY=81`, `ANSWER=82`, `UNREACHABLE=83`, `HOP=84`, and `EOS=85`. Tokenized rows contain `input_ids` and `prompt_length`. At inference, pass only `input_ids[:prompt_length]`.

Optional round trip:

```bash
python tokenize_split.py tg2-17-50000-160/train.jsonl
python decode_split.py tg2-17-50000-160/train.tokens.jsonl
```

The [tokenizer](tokenize_split.py) and [decoder](decode_split.py) write new files alongside their inputs. Neither overwrites existing output.

## How to read the results

Select the checkpoint using validation loss. On held-out graphs, generate up to 16 tokens from the prompt alone. Count a prediction as correct only if the decoded distance matches exactly. Missing EOS and malformed completions count as wrong.

| Reference rule | 1–7 + unreachable | 1–15 + unreachable |
|---|---:|---:|
| Uniform random guess (expected) | 12.5% | 6.25% |
| Check one and two hops, otherwise predict unreachable | 37.5% | 18.75% |

These are **reference scores, not trained-model results**. The two-hop rule gets exactly three classes right. Beating it does not establish that a model learned BFS. Inspect performance by distance, on unreachable pairs, and after renaming nodes or reordering edges.

### Experimental limits

- [Generation](generate.py) plants a directed path and constrains extra edges so all requested distances exist. These graphs are not a uniform sample of real networks. Local features can still correlate with distance.
- The [verifier](verify.py) checks a node-name-invariant signature based on node degrees and directed endpoint degrees. This excludes relabeled copies across splits, but can also exclude unrelated graphs. Repeated structures within a split are possible.
- Questions share graphs. Keep the supplied graph-level splits, shuffle rows within training, and never expose one query's completion to another. For confidence intervals, resample graphs rather than individual rows.
- Record the Python and package versions, seed, and generator arguments. Repeat across seeds before drawing architectural conclusions.

## Related work

- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759) — the inspiration for a constrained training domain.
- [Can Language Models Solve Graph Problems in Natural Language?](https://arxiv.org/abs/2305.10037) — graph reasoning benchmarks.
- [Transformers Provably Learn Algorithmic Solutions for Graph Connectivity, But Only with the Right Data](https://arxiv.org/abs/2510.19753) — why training distributions and shortcut baselines matter.
