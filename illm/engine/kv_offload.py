import torch


class KVOffloadStore:

    def __init__(self, kv_cache, block_size, max_bytes):
        self.kv_cache = kv_cache
        self.block_size = block_size
        self.max_bytes = max_bytes
        self.saved = {}
        self.used_bytes = 0
        self.stats = {"saves": 0, "restores": 0, "fallbacks": 0, "bytes_restored": 0, "tokens_restored": 0}

    def save(self, seq):
        num_tokens = seq.num_computed_tokens
        if num_tokens == 0:
            return
        num_blocks = (num_tokens + self.block_size - 1) // self.block_size
        pages = torch.tensor(seq.block_table[0:num_blocks], device=self.kv_cache.device)
        rows = self.kv_cache.index_select(2, pages)
        if self.used_bytes + rows.nbytes > self.max_bytes:
            self.stats["fallbacks"] += 1
            return
        host_rows = torch.empty(rows.shape, dtype=rows.dtype, device="cpu", pin_memory=rows.is_cuda)
        host_rows.copy_(rows, non_blocking=True)
        self.saved[seq.seq_id] = (host_rows, num_tokens, seq.num_prefill_tokens)
        self.used_bytes += rows.nbytes
        self.stats["saves"] += 1

    def drop(self, seq_id):
        if seq_id in self.saved:
            self.used_bytes -= self.saved.pop(seq_id)[0].nbytes

    def restore(self, seq, block_manager):
        if seq.seq_id not in self.saved:
            return False
        host_rows, num_tokens, num_prefill_tokens = self.saved[seq.seq_id]
        self.drop(seq.seq_id)
        num_blocks = host_rows.shape[2]
        if not block_manager.can_reserve(num_blocks):
            self.stats["fallbacks"] += 1
            return False
        seq.block_table = block_manager.reserve(num_blocks)
        pages = torch.tensor(seq.block_table, device=self.kv_cache.device)
        self.kv_cache.index_copy_(2, pages, host_rows.to(self.kv_cache.device, non_blocking=True))
        block_manager.record_computed_tokens(seq, 0, num_tokens)
        seq.num_computed_tokens = num_tokens
        seq.num_prefill_tokens = num_prefill_tokens
        self.stats["restores"] += 1
        self.stats["bytes_restored"] += host_rows.nbytes
        self.stats["tokens_restored"] += num_tokens
        return True
