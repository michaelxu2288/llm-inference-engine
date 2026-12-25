import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from illm import LLM
from illm.engine.sequence import Sequence


def timed(function, *args):
    torch.cuda.synchronize()
    start = time.perf_counter()
    function(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def run_case(llm, num_tokens):
    runner = llm.model_runner
    manager = llm.scheduler.block_manager
    store = llm.scheduler.offload
    seq = Sequence(list(range(1000, 1000 + num_tokens)))
    manager.allocate(seq, num_tokens)
    recompute_ms = timed(runner.run_rows, seq, num_tokens, 0)
    manager.record_computed_tokens(seq, 0, num_tokens)
    seq.num_computed_tokens = num_tokens
    before = runner.kv_cache[:, :, seq.block_table].clone()

    save_ms = timed(store.save, seq)
    runner.kv_cache[:, :, seq.block_table] = 0
    manager.evict(seq)
    restore_ms = timed(store.restore, seq, manager)
    assert torch.equal(before, runner.kv_cache[:, :, seq.block_table])
    manager.deallocate(seq)
    return recompute_ms, save_ms, restore_ms, before.nbytes / 1e6


parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
args = parser.parse_args()
llm = LLM(args.model, max_model_len=5120, max_num_seqs=4, max_num_batched_tokens=5120,
          enable_prefix_caching=False, kv_offload=True)
run_case(llm, 256)
print("tokens MB recompute_ms save_ms restore_ms speedup")
for num_tokens in [256, 1024, 4096]:
    recompute_times = []
    save_times = []
    restore_times = []
    for _ in range(5):
        recompute_ms, save_ms, restore_ms, megabytes = run_case(llm, num_tokens)
        recompute_times.append(recompute_ms)
        save_times.append(save_ms)
        restore_times.append(restore_ms)
    recompute_ms = statistics.median(recompute_times)
    save_ms = statistics.median(save_times)
    restore_ms = statistics.median(restore_times)
    print(num_tokens, round(megabytes, 1), round(recompute_ms, 1), round(save_ms, 1),
          round(restore_ms, 1), round(recompute_ms / restore_ms))
llm.exit()
