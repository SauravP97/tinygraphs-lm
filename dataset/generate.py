"""Generate distance-balanced directed TinyGraphs V2 (Python 3.10+, no packages)."""

import argparse
from collections import deque
import json
from pathlib import Path
import random

from tokens import encode


# Name, family, minimum and maximum nodes, maximum sampled finite distance.
EVAL = [
    ('valid', 'random', 10, 20, 7),
    ('test', 'random', 10, 20, 7),
    ('test_21_40', 'random', 21, 40, 7),
    ('test_41_80', 'random', 41, 80, 7),
    ('test_long_17_20', 'random', 17, 20, 15),
    ('test_long_21_40', 'random', 21, 40, 15),
    ('test_long_41_80', 'random', 41, 80, 15),
    ('test_chain', 'chain', 17, 80, 15),
    ('test_tree', 'tree', 20, 80, 15),
    ('test_grid', 'grid', 17, 80, 15),
]


def train_sizes(rng):
    # 112 graphs per block, each with exactly 8 questions. For m edges,
    # sum of next-token lengths = 8*(2*m+5) + (1+...+7) + 1 = 16*m+69.
    sizes = list(range(10, 21)) * 10 + [rng.randint(10, 20) for _ in range(2)]
    rng.shuffle(sizes)
    counts = [rng.randint(n+1, 2*n) for n in sizes]
    delta = 2642 - sum(counts)
    while delta:
        i = rng.randrange(len(sizes))
        change = 1 if delta > 0 else -1
        if sizes[i] < counts[i] + change <= 2*sizes[i]:
            counts[i] += change
            delta -= change
    return zip(sizes, counts)


def random_edges(rng, n, m, k):
    # Plant a directed path. Assign each other vertex a level and attach it
    # to a predecessor. Edges can advance at most one level, so no shortcut
    # can invalidate the planted path. A one-way cut guarantees a negative.
    depth = rng.randint(k, min(n-1, k+5))
    cut = rng.randint(2, depth-1)
    levels = list(range(depth+1))
    edges = [(i, i+1) for i in range(depth)]
    for v in range(depth+1, n):
        level = rng.randint(1, depth)
        levels.append(level)
        edges.append((level-1, v))
    present = set(edges)
    for _ in range(100*m):
        if len(edges) == m:
            break
        a, b = rng.randrange(n), rng.randrange(n)
        if a == b or levels[b] > levels[a]+1 or levels[b] < cut <= levels[a]:
            continue
        if (a, b) not in present:
            present.add((a, b))
            edges.append((a, b))
    if len(edges) != m:
        raise RuntimeError('Edge budget infeasible')
    return edges


def graph(rng, family, n, m, k):
    if family == 'random':
        edges = random_edges(rng, n, m, k)
    elif family == 'chain':
        edges = [(i, i+1) for i in range(n-1)]
    elif family == 'tree':
        edges = [(i, i+1) for i in range(k)]
        # Force a fork, excluding the directed chains in the other split.
        edges.append((rng.randrange(k), k+1))
        for v in range(k+2, n):
            edges.append((rng.randrange(v), v))
    elif family == 'grid':
        # Monotone rectangular grids with paths of at least k steps.
        h, w = rng.choice([(i, j) for i in range(2, 9) for j in range(i, 41)
                           if i*j <= 80 and i+j-2 >= k])
        n = h*w
        edges = [(v, v+1) for v in range(n) if v % w < w-1]
        edges += [(v, v+w) for v in range(n-w)]
    else:
        raise ValueError('Unknown graph family')
    if rng.randrange(2):
        edges = [(v, u) for u, v in edges]
    return n, edges


def queries(rng, adj, indeg, k):
    # Randomize the source per distance by sampling over all ordered pairs.
    # d=0 is an internal bucket for unreachable, never a self-query.
    buckets = [[] for _ in range(k+1)]
    for start, out in enumerate(adj):
        if not out:
            continue
        dist = [-1] * len(adj)
        dist[start] = 0
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = dist[u]+1
                    queue.append(v)
        for end, hops in enumerate(dist):
            if 1 <= hops <= k:
                buckets[hops].append((start, end))
            elif hops < 0 and indeg[end]:
                buckets[0].append((start, end))
    if not all(buckets):
        raise RuntimeError('Missing distance bucket')
    result = [(*rng.choice(options), d or None) for d, options in enumerate(buckets)]
    rng.shuffle(result)
    return result


def bundle(rng, family, n, m, k, reserved, held, seen):
    for _ in range(1000):
        count, edges = graph(rng, family, n, m, k)
        adj = [[] for _ in range(count)]
        indeg = [0] * count
        for u, v in edges:
            adj[u].append(v)
            indeg[v] += 1
        degrees = [(indeg[i], len(adj[i])) for i in range(count)]
        # Isomorphic graphs necessarily have the same degree signature. Some
        # unrelated graphs are rejected as well. Reserve across splits only.
        signature = (tuple(sorted(degrees)), tuple(sorted((degrees[a], degrees[b]) for a, b in edges)))
        if signature in reserved:
            continue
        ids = rng.sample(range(80), count)
        labeled = [(ids[u], ids[v]) for u, v in edges]
        identity = bytes(x for e in sorted(labeled) for x in e)
        if identity in seen:
            continue
        seen.add(identity)
        if held is not None:
            held.add(signature)
        rng.shuffle(labeled)
        nodes = sorted(ids)
        return [dict(nodes=nodes, edges=labeled, source=ids[s], target=ids[t],
                     shortest_distance=d) for s, t, d in queries(rng, adj, indeg, k)]
    raise RuntimeError('Failed to draw a distinct graph')


def write_split(folder, name, family, k, sizes, rng, reserved):
    held = None if name == 'train' else set()
    seen = set()
    count = positions = 0
    with (folder / (name + '.jsonl')).open('x', encoding='utf-8', newline='\n') as dest:
        for n, m in sizes:
            rows = bundle(rng, family, n, m, k, reserved, held, seen)
            for row in rows:
                prompt, completion = encode(row)
                if len(prompt)+len(completion) > 320:
                    raise RuntimeError('Context overflow')
                positions += len(prompt)+len(completion)-1
                dest.write(json.dumps(row, separators=(',', ':')) + '\n')
                count += 1
    if held is not None:
        reserved.update(held)
    print(f'{name}: {count:,} queries; {positions:,} next-token targets', flush=True)
    return dict(family=family, max_distance=k, graphs=len(seen), rows=count,
                per_class=count//(k+1), next_token_targets=positions)


def eval_sizes(rng, low, high, graphs):
    for _ in range(graphs):
        n = rng.randint(low, high)
        yield n, rng.randint(n+1, min(2*n, 149))


def generate(folder, seed, blocks, eval_rows):
    folder.mkdir(mode=0o700)
    splits, reserved = {}, set()
    for name, family, low, high, k in EVAL:
        rng = random.Random(f'tg2:{seed}:{name}')
        sizes = eval_sizes(rng, low, high, eval_rows//(k+1))
        splits[name] = write_split(folder, name, family, k, sizes, rng, reserved)
    rng = random.Random(f'tg2:{seed}:train')
    sizes = (size for _ in range(blocks) for size in train_sizes(rng))
    splits['train'] = write_split(folder, 'train', 'random', 7, sizes, rng, reserved)
    if splits['train']['next_token_targets'] != blocks*50_000:
        raise RuntimeError('Training budget mismatch')
    manifest = dict(version=2, seed=seed, train_tokens=blocks*50_000, eval_rows=eval_rows, splits=splits)
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--train-tokens', type=int, default=50_000, help='Multiples of 50,000')
    parser.add_argument('--eval-rows', type=int, default=160, help='Per split, multiple of 16')
    args = parser.parse_args()
    if not (0 <= args.seed < 2**31 and 50_000 <= args.train_tokens <= 100_000_000
            and args.train_tokens % 50_000 == 0 and 16 <= args.eval_rows <= 20_000
            and args.eval_rows % 16 == 0):
        parser.error('Use a 31-bit seed, 50k–100M targets in 50k blocks, and 16–20000 eval rows in multiples of 16.')
    output = Path(f'tg2-{args.seed}-{args.train_tokens}-{args.eval_rows}')
    if output.exists():
        parser.error(f'{output} already exists; choose a new working directory')
    generate(output, args.seed, args.train_tokens//50_000, args.eval_rows)
    print('Saved to', output)
