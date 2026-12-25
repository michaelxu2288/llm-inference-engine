import copy
import dataclasses

import torch

from illm.engine.cuda_graphs import GraphInputs, graph_sizes, pick_size
from illm.utils.context import get_context, use_context


def move_context(context, device):
    changes = {}
    for field in dataclasses.fields(context):
        value = getattr(context, field.name)
        if isinstance(value, torch.Tensor):
            changes[field.name] = value.to(device, non_blocking=True)
    return dataclasses.replace(context, **changes)


def split_groups(count, num_groups):
    num_groups = min(count, num_groups)
    groups = []
    start = 0
    for index in range(num_groups):
        size = count // num_groups
        if index < count % num_groups:
            size += 1
        groups.append((start, start + size))
        start += size
    return groups


class PipelineModel:

    def __init__(self, runner):
        self.model = runner.model
        self.layers = runner.model.model.layers
        self.half = len(self.layers) // 2
        self.device = torch.device("cuda:1")
        far_rope = copy.deepcopy(self.layers[self.half].self_attn.rotary_emb)
        for layer in self.layers[self.half:]:
            layer.self_attn.rotary_emb = far_rope
            layer.to(self.device)
        self.model.model.norm.to(self.device)
        self.model.lm_head.to(self.device)

        shape = list(runner.kv_cache.shape)
        dtype = runner.kv_cache.dtype
        shape[1] = self.half
        near_cache = torch.empty(shape, dtype=dtype, device="cuda:0")
        shape[1] = len(self.layers) - self.half
        far_cache = torch.empty(shape, dtype=dtype, device=self.device)
        runner.kv_cache = near_cache
        for index in range(len(self.layers)):
            attention = self.layers[index].self_attn.attn
            if index < self.half:
                attention.k_cache = near_cache[0, index]
                attention.v_cache = near_cache[1, index]
            else:
                attention.k_cache = far_cache[0, index - self.half]
                attention.v_cache = far_cache[1, index - self.half]
        torch.cuda.empty_cache()

    def first_stage(self, input_ids, positions):
        hidden = self.model.model.embed_tokens(input_ids)
        residual = None
        for layer in self.layers[0:self.half]:
            hidden, residual = layer(positions, hidden, residual)
        return hidden, residual

    def second_stage(self, hidden, residual, positions):
        for layer in self.layers[self.half:]:
            hidden, residual = layer(positions, hidden, residual)
        hidden, _ = self.model.model.norm(hidden, residual)
        return self.model.compute_logits(hidden)

    def run(self, input_ids, positions):
        hidden, residual = self.first_stage(input_ids, positions)
        far_context = move_context(get_context(), self.device)
        with torch.cuda.device(self.device), use_context(far_context):
            logits = self.second_stage(
                hidden.to(self.device), residual.to(self.device), positions.to(self.device),
            )
        return logits.to("cuda:0")


class PipelineGraphRunner:

    def __init__(self, runner):
        self.runner = runner
        self.pipeline = runner.pipeline
        self.device = runner.pipeline.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.sizes = graph_sizes(runner.config.max_num_seqs)
        self.graphs = {}
        with torch.inference_mode():
            for size in self.sizes:
                self.graphs[size] = self.capture(size)

    def capture(self, size):
        pipeline = self.pipeline
        near = GraphInputs(size, self.runner.config, "cuda:0")
        far = GraphInputs(size, self.runner.config, self.device)
        near.fill([])
        far.fill([])
        first_graph = torch.cuda.CUDAGraph()
        second_graph = torch.cuda.CUDAGraph()
        with use_context(near.context):
            for _ in range(2):
                hidden, residual = pipeline.first_stage(near.input_ids, near.positions)  # warm up
            torch.cuda.synchronize()
            with torch.cuda.graph(first_graph):
                hidden, residual = pipeline.first_stage(near.input_ids, near.positions)
            torch.cuda.synchronize()
        far_hidden = torch.zeros_like(hidden, device=self.device)
        far_residual = torch.zeros_like(residual, device=self.device)
        with torch.cuda.device(self.device), use_context(far.context):
            for _ in range(2):
                pipeline.second_stage(far_hidden, far_residual, far.positions)
            torch.cuda.synchronize()
            with torch.cuda.graph(second_graph, stream=self.stream):
                logits = pipeline.second_stage(far_hidden, far_residual, far.positions)
            torch.cuda.synchronize()
        return near, far, first_graph, second_graph, hidden, residual, far_hidden, far_residual, logits

    @torch.inference_mode()
    def run(self, seqs):
        outputs = []
        for start, end in split_groups(len(seqs), self.runner.config.pipeline_microbatches):
            group = seqs[start:end]
            size = pick_size(self.sizes, len(group))
            near, far, first_graph, second_graph, hidden, residual, far_hidden, far_residual, logits = self.graphs[size]
            near.fill(group)
            far.fill(group)
            first_graph.replay()
            far_hidden.copy_(hidden, non_blocking=True)
            far_residual.copy_(residual, non_blocking=True)
            temperatures = self.runner.prepare_sample(group).to(self.device, non_blocking=True)
            with torch.cuda.device(self.device):
                second_graph.replay()
                outputs.append(self.runner.sampler(logits[0:len(group)], temperatures))
        tokens = []
        for output in outputs:
            tokens.extend(output.tolist())  # first wait
        return tokens
