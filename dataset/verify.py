"""Check a local TinyGraphs V2 release, independently of generation BFS."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from tokens import decode, encode


SPLITS = {
    'valid': (10, 20, 7), 'test': (10, 20, 7),
    'test_21_40': (21, 40, 7), 'test_41_80': (41, 80, 7),
    'test_long_17_20': (17, 20, 15), 'test_long_21_40': (21, 40, 15),
    'test_long_41_80': (41, 80, 15), 'test_chain': (17, 80, 15),
    'test_tree': (20, 80, 15), 'test_grid': (17, 80, 15), 'train': (10, 20, 7),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    require(path.is_file() and not path.is_symlink(), 'Expected a regular local file')
    with path.open('rb') as stream:
        while line := stream.readline(65537):
            require(len(line) <= 65536, 'Record too long')
            yield json.loads(line)


def shortest(pred, start, end):
    # Reverse, layer-by-layer set expansion from the target, not forward BFS.
    frontier = {end}
    visited = set()
    d = 0
    while frontier:
        if start in frontier:
            return d
        visited.update(frontier)
        frontier = set().union(*(pred[v] for v in frontier)) - visited
        d += 1
    return None


def check_graph(name, nodes, edges, lo, hi):
    require(lo <= len(nodes) <= hi and nodes == sorted(set(nodes)) and
            all(type(u) is int and 0 <= u < 80 for u in nodes), 'Node range')
    n = len(nodes)
    pred = {u: set() for u in nodes}
    adj = {u: set() for u in nodes}
    for a, b in edges:
        require(a != b and b not in adj[a], 'Loop or duplicate edge')
        pred[b].add(a)
        adj[a].add(b)
    connected = {nodes[0]}
    for _ in range(n):
        next_set = connected.union(*(pred[u] | adj[u] for u in connected))
        if next_set == connected:
            break
        connected = next_set
    require(len(connected) == n, 'Not weakly connected')
    deg = {u: (len(pred[u]), len(adj[u])) for u in nodes}
    if name in ('test_tree', 'test_chain'):
        require(len(edges) == n-1, 'Not a tree')
        require((max(map(sum, deg.values())) == 2) == (name == 'test_chain'), 'Chain/tree mismatch')
    elif name == 'test_grid':
        require(any(n % h == 0 and len(edges) == 2*n-h-n//h for h in range(2, 9)), 'Grid dimensions')
        require(max(max(x) for x in deg.values()) <= 2, 'Grid degree')
    else:
        require(n < len(edges) <= min(2*n, 149), 'Random graph edge count')
    key = (tuple(sorted(deg.values())), tuple(sorted((deg[u], deg[v]) for u, v in edges)))
    return pred, adj, key


def check_split(folder, name, spec, reserved, manifest):
    lo, hi, k = spec
    current, seen = set(), set()
    histogram = Counter()
    count = correct = targets = 0
    batch = []
    for row in records(folder / (name + '.jsonl')):
        batch.append(row)
        if len(batch) < k+1:
            continue
        nodes, edges = row['nodes'], row['edges']
        pred, adj, key = check_graph(name, nodes, edges, lo, hi)
        require(key not in reserved, 'Structural overlap across splits')
        if name != 'train':
            current.add(key)
        identity = bytes(v for edge in sorted(edges) for v in edge)
        require(identity not in seen, 'Duplicate labeled graph')
        seen.add(identity)
        classes = set()
        for query in batch:
            require(query['nodes'] == nodes and query['edges'] == edges, 'Mismatched group')
            s, t, d = query['source'], query['target'], query['shortest_distance']
            require(s != t and adj[s] and pred[t], 'Trivial query')
            require(d == shortest(pred, s, t), f'Wrong distance in {name}, row {count+1}')
            classes.add(d)
            histogram[d] += 1
            guess = 1 if t in adj[s] else 2 if adj[s] & pred[t] else None
            correct += int(d == guess)
            prompt, answer = encode(query)
            require(prompt == [80, *(x for edge in edges for x in edge), 81, s, t, 82], 'Prompt leak')
            require(decode(answer) == d and len(prompt)+len(answer) <= 320, 'Encoding error')
            count += 1
            targets += len(prompt) + len(answer) - 1
        require(classes == {None, *range(1, k+1)}, 'Class balance')
        batch.clear()
    require(not batch and count > 0, 'Missing or incomplete graph')
    require(all(value == len(seen) for value in histogram.values()), 'Histogram mismatch')
    require(correct == 3*len(seen), 'Unexpected two-hop baseline')
    reserved.update(current)
    stats = manifest['splits'][name]
    require(stats['graphs'] == len(seen) == stats['per_class'] and stats['rows'] == count
            and stats['next_token_targets'] == targets and stats['max_distance'] == k, 'Bad manifest')
    if name == 'train':
        require(targets == manifest['train_tokens'] and count*50000 == targets*896, 'Training budget')
    else:
        require(count == manifest['eval_rows'], 'Evaluation row count')
    print(f'OK {name}: {count:,} rows, {len(seen):,}/class, {targets:,} targets, '
          f'two-hop accuracy {100*correct/count:.2f}%', flush=True)


def verify(folder):
    require(folder.is_dir() and not folder.is_symlink(), 'Expected local data directory')
    path = folder / 'manifest.json'
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 65536, 'Bad manifest file')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    require(manifest['version'] == 2 and set(manifest['splits']) == set(SPLITS), 'Wrong version or splits')
    reserved = set()
    for name, spec in SPLITS.items():
        check_split(folder, name, spec, reserved, manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?', default='data')
    args = parser.parse_args()
    if not re.fullmatch(r'data|sample|tg2-[0-9]{1,10}-[0-9]{1,9}-[0-9]{1,5}', args.folder):
        parser.error('Pass the data folder name from its parent directory')
    verify(Path(args.folder))
