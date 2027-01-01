# TinyGraphs V2 · Predict directed shortest distance

Each line is a JSON object. Read `edges` as directed unit-cost pairs `[from,to]`. Given the edges, `source` and `target`, predict `shortest_distance` (number of edges) or JSON `null` if the target is unreachable. No self-queries. Positive distances are integers, not strings. `nodes` is redundant: each node occurs in the edge list. There is no separate `reachable` field.

**Do not train on raw JSON.** Example (abbreviated graph for illustration):

```json
{"nodes":[4,6,9],"edges":[[6,9],[4,6]],"source":4,"target":9,"shortest_distance":2}
```

Use `tokens.prompt_ids(row)` at inference. For training, `prompt, completion = tokens.encode(row)` returns `[80,6,9,4,6,81,4,9,82]` and `[84,84,85]` for this example. Each ID is one token. IDs 0–79 are node names, 80 GRAPH, 81 QUERY, 82 ANSWER, 83 UNREACHABLE, 84 HOP, 85 EOS. Unreachable = `[83,85]`. Decode with `tokens.decode(completion)`; score malformed or truncated completions as incorrect. Start generation from the prompt only, stop at EOS, and permit 16 generated tokens for this benchmark. Do **not** cap generation at 7 hops. Repeating HOP permits but does not guarantee extrapolation. The numeric label can instead supervise a distance regressor with a separate reachability head.

## Run

Extract into a local, writable folder outside any source checkout. Standard-library Python 3.10+ only. The full archive includes `data/`; the starter archive includes `sample/`. From the extracted directory:

```bash
python verify.py data       # full release
python verify.py sample     # starter release
```

To generate a replacement in a fresh directory alongside the scripts:

```bash
python generate.py --train-tokens 50000000 --eval-rows 2000 --seed 17
python verify.py tg2-17-50000000-2000
```

`python generate.py` alone generates a small demonstration (50,000 training targets and 160 evaluation rows per split). Budgets are multiples of 50,000 and evaluation sizes multiples of 16. The generator refuses to overwrite. Keep the seed, options and Python version fixed to reproduce the data. **Do not mix releases, samples or seeds:** split checks apply within one run only; the sample is for checking code, not additional evaluation data.

## Full release

| JSONL split | Nodes | Labels per graph | Graphs | Examples |
|---|---|---|---:|---:|
| `train` | 10–20 | 1–7 and null | 112,000 | 896,000 |
| `valid`, `test` | 10–20 | 1–7 and null | 250 each | 2,000 each |
| `test_21_40`, `test_41_80` | 21–40, 41–80 | 1–7 and null | 250 each | 2,000 each |
| `test_long_17_20` | 17–20 | 1–15 and null | 125 | 2,000 |
| `test_long_21_40`, `test_long_41_80` | 21–40, 41–80 | 1–15 and null | 125 each | 2,000 each |
| `test_chain`, `test_tree`, `test_grid` | family dependent | 1–15 and null | 125 each | 2,000 each |

Long splits include short queries for within-graph comparison. Report 8–15 separately. The chain, branching-tree and rectangular-grid splits also change the graph family. They include repeated structures under distinct node labelings; they are not 125 distinct topologies. Use `valid` only for selection. Keep all test splits held out.

## Using the budget correctly

- One row = one independent causal sequence. **Shuffle rows for training** and reset attention between queries. Rows for a graph are adjacent on disk. Don't give the model earlier queries and answers on the same graph. Mask all padding. Feed `sequence[:-1]` to predict `sequence[1:]` where `sequence = prompt + completion`. Max combined length is 319. For answer-only loss, separately count supervised completion tokens.
- A graph with m edges contributes 8 queries and `16m + 69` next-token positions. Each 112-graph block contains 2,642 edges in total and contributes exactly 50,000 positions. The 50M budget counts non-padding shifted positions, **not** 50M labeled answers. One pass per architecture uses 100M total for the paired pilot. No changes to the original natural-language model trainer are included; it requires a graph-aware loader and the fixed vocabulary.
- Do not expose the true completion length via the evaluation input or padding. Compare exact-match accuracy by distance, unreachable accuracy and accuracy under edge reorderings and node renaming. Bootstrap by graph, not row. A baseline checking one hop, then two, otherwise guessing unreachable scores 37.5% on short splits and 18.75% on long splits by construction. Balance reduces this shortcut but doesn't rule out other shortcuts.

## Construction and validation

Random splits use constrained directed graphs, **not** uniform random graphs. A planted path, bounded forward edges and a one-way cut guarantee candidate pairs of every required distance and at least one unreachable pair. The generator randomly reverses all edges, relabels nodes from the same pool in every split, and shuffles edges. It samples one ordered pair per class per graph from BFS results. Negative queries require a non-sink source and nonzero target in-degree. Labels are balanced even conditional on the individual graph, but the local neighborhoods of source and target may still be predictive. Use caution interpreting transfer to natural networks.

For split separation, V2 rejects any graph with the same sorted node-degree pairs and directed endpoint-degree pairs as a previously reserved split. This conservatively excludes relabeled copies and some unrelated graphs. Labeled graphs are unique within each split; questions intentionally reuse their parent graph. The verifier independently expands predecessors from the destination, checks exact distances and graph groups, validates class balance, recomputes encoded token counts and scores the two-hop baseline.
