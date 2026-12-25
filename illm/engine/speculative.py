from illm.config import Config
from illm.engine.block_manager import PagedKVBlockManager
from illm.engine.llm_engine import LLMEngine, RequestOutput
from illm.engine.model_runner import ModelRunner
from illm.engine.sequence import Sequence
from illm.sampling_params import SamplingParams


def set_tokens(seq, token_ids):
    seq.token_ids = list(token_ids)
    seq.num_tokens = len(seq.token_ids)
    seq.last_token = seq.token_ids[-1]


class SpeculativeEngine(LLMEngine):

    def __init__(self, model, draft_model, draft_length=4, **kwargs):
        super().__init__(model, **kwargs)
        draft_config = Config(
            draft_model,
            max_num_batched_tokens=self.config.max_model_len,
            max_num_seqs=1,
            max_model_len=self.config.max_model_len,
            block_size=self.config.block_size,
            enable_prefix_caching=False,
        )
        self.draft_runner = ModelRunner(draft_config)
        self.draft_manager = PagedKVBlockManager(
            draft_config.num_kv_blocks,
            block_size=draft_config.block_size,
            enable_prefix_caching=False,
        )
        self.draft_length = draft_length
        self.reset_speculation()

    def reset_speculation(self):
        self.draft = None
        self.draft_owner = None
        self.num_proposed = 0
        self.num_accepted = 0
        self.num_rounds = 0

    def get_speculation_stats(self):
        return {
            "proposed_draft_tokens": self.num_proposed,
            "accepted_draft_tokens": self.num_accepted,
            "verification_rounds": self.num_rounds,
        }

    def exit(self):
        if not self.exited:
            self.draft_runner.exit()
        super().exit()

    def can_speculate(self):
        scheduler = self.scheduler
        if len(scheduler.running) != 1 or len(scheduler.waiting) > 0 or len(scheduler.preempted) > 0:
            return False
        seq = scheduler.running[0]
        is_decoding = seq.num_completion_tokens > 0 and seq.num_computed_tokens == len(seq) - 1
        tokens_left = seq.max_tokens - seq.num_completion_tokens
        return is_decoding and seq.temperature == 0 and tokens_left > 1

    def step(self):
        if self.can_speculate():
            return self.speculative_step(self.scheduler.running[0])
        outputs, work = super().step()
        if self.can_speculate() and self.scheduler.running[0].num_completion_tokens == 1:
            self.start_draft(self.scheduler.running[0])
        return outputs, work

    def start_draft(self, seq):
        if self.draft is not None:
            self.draft_manager.deallocate(self.draft)
        self.draft = Sequence(list(seq.token_ids), SamplingParams(temperature=0, max_tokens=1))
        self.draft_owner = seq.seq_id
        self.run_draft(len(seq) - 1, 0)

    def run_draft(self, end, num_sampled):
        count = end - self.draft.num_computed_tokens
        self.draft_manager.allocate(self.draft, count)
        tokens = self.draft_runner.run_rows(self.draft, count, num_sampled)
        self.draft.num_computed_tokens = end
        return tokens

    def speculative_step(self, seq):
        if self.draft_owner != seq.seq_id:
            self.start_draft(seq)
        committed = list(seq.token_ids)
        length = min(self.draft_length, seq.max_tokens - seq.num_completion_tokens - 1)

        set_tokens(self.draft, committed)
        proposed = []
        for _ in range(length):
            token = self.run_draft(len(self.draft), 1)[0]
            self.draft.append_token(token)
            proposed.append(token)

        manager = self.scheduler.block_manager
        set_tokens(seq, committed + proposed)
        manager.allocate(seq, length + 1)
        targets = self.model_runner.run_rows(seq, length + 1, length + 1)
        set_tokens(seq, committed)

        agreed = 0
        while agreed < length and proposed[agreed] == targets[agreed]:
            agreed += 1
        new_tokens = []
        for token in targets[0:agreed + 1]:
            manager.record_computed_tokens(seq, seq.num_computed_tokens, 1)
            seq.num_computed_tokens += 1
            self.scheduler._append_and_maybe_finish(seq, token)
            new_tokens.append(token)
            if seq.is_finished:
                self.seqs.pop(seq.seq_id, None)
                break

        valid = len(committed) - 1 + len(new_tokens)
        self.draft.num_computed_tokens = min(self.draft.num_computed_tokens, valid)  # roll back
        self.num_proposed += length
        self.num_accepted += min(agreed, len(new_tokens))
        self.num_rounds += 1
        output = RequestOutput(seq.seq_id, new_tokens, seq.is_finished, seq.finish_reason)
        return [output], -(length + 1)
