"""One ID per node or control token. No learned tokenizer, no distance limit at 7."""

GRAPH, QUERY, ANSWER, UNREACHABLE, HOP, EOS = range(80, 86)
VOCAB_SIZE = 86


def prompt_ids(row):
    return [GRAPH, *(x for edge in row['edges'] for x in edge),
            QUERY, row['source'], row['target'], ANSWER]


def encode(row):
    distance = row['shortest_distance']
    if distance is None:
        return prompt_ids(row), [UNREACHABLE, EOS]
    if type(distance) is not int or not 1 <= distance < 80:
        raise ValueError('Expected positive distance or null')
    return prompt_ids(row), [HOP]*distance + [EOS]


def decode(completion):
    """Decode a list ending in EOS. Count invalid outputs as incorrect, not null."""
    if completion == [UNREACHABLE, EOS]:
        return None
    if (2 <= len(completion) <= 80 and completion[-1] == EOS
            and all(token == HOP for token in completion[:-1])):
        return len(completion)-1
    raise ValueError('Invalid distance prediction')


def decode_row(row):
    ids, p = row['input_ids'], row['prompt_length']
    prompt = ids[:p]
    if len(prompt) < 7 or (prompt[0], prompt[-4], prompt[-1]) != (GRAPH, QUERY, ANSWER):
        raise ValueError('Invalid TinyGraphs V2 prompt')
    nodes = prompt[1:-4]  # GRAPH, edge pairs, QUERY, source, target, ANSWER
    if len(nodes) % 2:
        raise ValueError('Incomplete edge pair')
    return {
        'nodes': sorted(set(nodes)),
        'edges': [nodes[i:i+2] for i in range(0, len(nodes), 2)],
        'source': prompt[-3],
        'target': prompt[-2],
        'shortest_distance': decode(ids[p:]),
    }