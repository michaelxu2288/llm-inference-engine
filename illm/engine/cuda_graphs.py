import torch

from illm.utils.context import Context, use_context


def graph_sizes(max_num_seqs):
    sizes = [1]
    while sizes[-1] < max_num_seqs:
        sizes.append(sizes[-1] * 2)
    return sizes


def pick_size(sizes, count):
    for size in sizes:
        if size >= count:
            return size


def pinned(values, dtype):
    return torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True)


def decode_rows(seqs, size, config):
    block_size = config.block_size
    width = (config.max_model_len + block_size - 1) // block_size
    ids = []
    positions = []
    slots = []
    lengths = []
    tables = []
    for seq in seqs:
        position = seq.num_computed_tokens
        page = seq.block_table[position // block_size]
        ids.append(seq.last_token)
        positions.append(position)
        slots.append(page * block_size + position % block_size)
        lengths.append(position + 1)
        tables.append(seq.block_table + [-1] * (width - len(seq.block_table)))
    for index in range(len(seqs), size):  # padding rows
        page = config.num_kv_blocks + index
        ids.append(0)
        positions.append(0)
        slots.append(page * block_size)
        lengths.append(1)
        tables.append([page] + [-1] * (width - 1))
    return ids, positions, slots, lengths, tables


class GraphInputs:

    def __init__(self, size, config, device):
        self.size = size
        self.config = config
        width = (config.max_model_len + config.block_size - 1) // config.block_size
        self.input_ids = torch.zeros(size, dtype=torch.int64, device=device)
        self.positions = torch.zeros(size, dtype=torch.int64, device=device)
        self.slots = torch.zeros(size, dtype=torch.int32, device=device)
        self.lengths = torch.ones(size, dtype=torch.int32, device=device)
        self.tables = torch.full((size, width), -1, dtype=torch.int32, device=device)
        split_tokens = 0
        if size <= 8:
            split_tokens = config.split_kv_tokens
        self.context = Context(
            is_prefill=False,
            slot_mapping=self.slots,
            block_tables=self.tables,
            context_lengths=self.lengths,
            query_lengths=(1,) * size,
            sequence_lengths=(config.max_model_len,) * size,
            decode_split_tokens=split_tokens,
        )

    def fill(self, seqs):
        ids, positions, slots, lengths, tables = decode_rows(seqs, self.size, self.config)
        self.input_ids.copy_(pinned(ids, torch.int64), non_blocking=True)
        self.positions.copy_(pinned(positions, torch.int64), non_blocking=True)
        self.slots.copy_(pinned(slots, torch.int32), non_blocking=True)
        self.lengths.copy_(pinned(lengths, torch.int32), non_blocking=True)
        self.tables.copy_(pinned(tables, torch.int32), non_blocking=True)


class DecodeGraphRunner:

    def __init__(self, runner):
        self.runner = runner
        self.sizes = graph_sizes(runner.config.max_num_seqs)
        self.inputs = {}
        self.graphs = {}
        self.logits = {}
        for size in self.sizes:
            self.capture(size)

    def capture(self, size):
        inputs = GraphInputs(size, self.runner.config, "cuda")
        inputs.fill([])
        graph = torch.cuda.CUDAGraph()
        with use_context(inputs.context):
            for _ in range(2):
                self.runner.run_model(inputs.input_ids, inputs.positions)  # warm up
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                logits = self.runner.run_model(inputs.input_ids, inputs.positions)
            torch.cuda.synchronize()
        self.inputs[size] = inputs
        self.graphs[size] = graph
        self.logits[size] = logits

    def run(self, seqs):
        size = pick_size(self.sizes, len(seqs))
        self.inputs[size].fill(seqs)
        self.graphs[size].replay()
        logits = self.logits[size][0:len(seqs)]
        return self.runner.sampler(logits, self.runner.prepare_sample(seqs)).tolist()
