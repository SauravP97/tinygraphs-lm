"""Directed edge embeddings for the TinyGraphs V2 Hugging Face notebooks.

Place this file next to train.ipynb and inference.ipynb. No retokenization.

Training: replace the old training_lists, collate and probe cell with:
    from edge_llama import EdgeLlamaForCausalLM, edge_collate as collate
    probe = collate([train[i] for i in range(8)])
In the model cell, keep the existing LlamaConfig and loss check, but use:
    model = EdgeLlamaForCausalLM(config)
Keep Trainer(remove_unused_columns=False via TrainingArguments), and save_pretrained.

Inference: load the NEW trained checkpoint with the custom class:
    from edge_llama import EdgeLlamaForCausalLM
    model = EdgeLlamaForCausalLM.from_pretrained(path_to_best_model).eval()
In both notebooks, keep parse_answer and replace predict with:
    def predict(prompts):
        return [parse_answer(ids) for ids in model.generate_graph(prompts)]

Run `python edge_llama.py` for a small offline CPU smoke test. Requires torch,
transformers and safetensors. No pretrained weights or Hub access required.
"""

import math
from tempfile import TemporaryDirectory

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM


# IDs used on disk by dataset/tokens.py. No new vocabulary entries are needed.
GRAPH, QUERY, ANSWER, UNREACHABLE, HOP, EOS = range(80, 86)
NO_EDGE = -1  # Node 0 is a real destination.
IGNORE = -100


def pack_prompt(prompt):
    """Return aligned token and destination lists for one unpadded V2 prompt.

    [G, a,b, c,d, Q,s,t,A] -> [G,a,c,Q,s,t,A] plus [-1,b,d,-1,-1,-1,-1].
    Only pairs before QUERY are bound. Query endpoints stay separate.
    """
    if not (7 <= len(prompt) <= 320 and len(prompt) % 2 == 1
            and prompt[0] == GRAPH and prompt[-4] == QUERY and prompt[-1] == ANSWER):
        raise ValueError('Expected GRAPH, one or more directed pairs, QUERY, s, t, ANSWER')
    flat = prompt[1:-4]
    if not all(type(v) is int and 0 <= v < GRAPH for v in flat + prompt[-3:-1]):
        raise ValueError('Node IDs must be integers in 0..79')
    ids = [GRAPH, *flat[::2], *prompt[-4:]]
    destinations = [NO_EDGE, *flat[1::2], NO_EDGE, NO_EDGE, NO_EDGE, NO_EDGE]
    return ids, destinations


def _batch_lists(examples, *, training):
    """Pack before padding. Inference takes prompts only, never labeled rows."""
    packed = []
    for item in examples:
        if training:
            raw, p = item['input_ids'], item['prompt_length']
            if type(p) is not int or not 7 <= p < len(raw) <= 320:
                raise ValueError('Invalid V2 prompt length or sequence length')
            prompt, answer = raw[:p], raw[p:]
            if answer != [UNREACHABLE, EOS] and not (
                2 <= len(answer) <= 80 and answer[-1] == EOS
                and all(token == HOP for token in answer[:-1])
            ):
                raise ValueError('Expected HOP(s) followed by EOS, or UNREACHABLE EOS')
        else:
            prompt, answer = item, []
        ids, dst = pack_prompt(prompt)
        packed.append((ids, dst, answer))
    if not packed:
        raise ValueError('Empty batch')

    width = max(len(ids) + len(answer) for ids, _, answer in packed)
    batch = {'input_ids': [], 'edge_dst': [], 'attention_mask': []}
    if training:
        batch['labels'] = []
    for ids, dst, answer in packed:
        n = len(ids) + len(answer)
        left, right = (0, width-n) if training else (width-n, 0)
        batch['input_ids'].append([EOS]*left + ids + answer + [EOS]*right)
        batch['edge_dst'].append([NO_EDGE]*left + dst + [NO_EDGE]*(len(answer)+right))
        batch['attention_mask'].append([0]*left + [1]*n + [0]*right)
        if training:
            # Llama shifts internally. The logit at ANSWER predicts the first label.
            batch['labels'].append([IGNORE]*len(ids) + answer + [IGNORE]*right)
    return batch


def edge_collate(rows):
    """HF Trainer data_collator for original V2 input_ids / prompt_length rows."""
    batch = _batch_lists(rows, training=True)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}


class EdgeLlamaForCausalLM(LlamaForCausalLM):
    """Llama with a shared node table and distinct source/destination projections."""

    def __init__(self, config):
        if config.vocab_size != 86:
            raise ValueError('TinyGraphs V2 requires vocab_size=86')
        super().__init__(config)
        d = config.hidden_size
        self.src_proj = nn.Linear(d, d, bias=False)
        self.dst_proj = nn.Linear(d, d, bias=False)
        self.post_init()

    def edge_embeddings(self, input_ids, edge_dst):
        """Both tensors have shape [batch, packed_length]. Result is [B,L,D]."""
        if input_ids.shape != edge_dst.shape or input_ids.ndim != 2:
            raise ValueError('Expected aligned [batch, length] IDs and edge destinations')
        embed = self.get_input_embeddings()
        ordinary = embed(input_ids)
        # The placeholder index is never used as an edge when edge_dst == -1.
        targets = embed(edge_dst.clamp_min(0))
        directed = (self.src_proj(ordinary) + self.dst_proj(targets)) / math.sqrt(2.0)
        return torch.where((edge_dst != NO_EDGE).unsqueeze(-1), directed, ordinary)

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                inputs_embeds=None, labels=None, edge_dst=None, **kwargs):
        # Training passes packed IDs. Cached decoding passes ordinary generated
        # token IDs, or the already embedded prefix on the initial call.
        if edge_dst is not None:
            if input_ids is None or inputs_embeds is not None:
                raise ValueError('edge_dst requires input_ids, not inputs_embeds')
            inputs_embeds = self.edge_embeddings(input_ids, edge_dst)
            input_ids = None
        elif labels is not None and inputs_embeds is None:
            raise ValueError('Use edge_collate; training requires edge_dst')
        return super().forward(input_ids=input_ids, inputs_embeds=inputs_embeds,
                               attention_mask=attention_mask, position_ids=position_ids,
                               labels=labels, **kwargs)

    @torch.no_grad()
    def generate_graph(self, prompts, max_new_tokens=16):
        """Greedily decode raw, unpadded prompts. Return completion ID lists only.

        As in the original notebook, parse up to and including the first EOS.
        The default budget allows 15 hops + EOS, not just the training distances.
        """
        if self.training:
            raise RuntimeError('Call model.eval() before generation')
        batch = _batch_lists(prompts, training=False)
        width = len(batch['input_ids'][0])
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= self.config.max_position_embeddings - width:
            raise ValueError('Invalid decoding budget for the packed context')
        tensors = {k: torch.tensor(v, device=self.device, dtype=torch.long)
                   for k, v in batch.items()}
        ids = tensors['input_ids']
        prefix = self.edge_embeddings(ids, tensors['edge_dst'])
        # Decoder-only HF generate uses inputs_embeds on the first pass and
        # input_ids for sequence bookkeeping. Cached steps embed only new IDs.
        output = super().generate(
            input_ids=ids, inputs_embeds=prefix, attention_mask=tensors['attention_mask'],
            max_new_tokens=max_new_tokens, use_cache=True, do_sample=False, num_beams=1,
            eos_token_id=EOS, pad_token_id=EOS, return_dict_in_generate=False,
        )
        if output.shape[1] <= width or not torch.equal(output[:, :width], ids):
            raise RuntimeError('Unexpected Transformers output prefix; check generation compatibility')
        return output[:, width:].tolist()
