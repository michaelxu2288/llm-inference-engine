class IncrementalDetokenizer:
    """Turns a stream of token ids into a stream of text.

    Qwen3 uses byte-level BPE, so a single character's UTF-8 bytes can span several tokens.
    Decoding one token at a time would emit U+FFFD (the replacement character) for the first
    half of such a character -- and once bytes are on the wire, they cannot be taken back. So we
    re-decode a small sliding window each time and only emit text that is complete, holding back
    anything that still ends in a partial character.
    """

    def __init__(self, tokenizer, skip_special_tokens: bool = True):
        self.tokenizer = tokenizer
        # The scheduler appends the EOS token before testing it, so <|im_end|> really is in the
        # token stream and would otherwise be shown to the client.
        self.skip = set(tokenizer.all_special_ids) if skip_special_tokens else set()
        self.token_ids: list[int] = []
        self.prefix_offset = 0
        self.read_offset = 0

    def _decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def decode(self, new_token_ids: list[int]) -> str:
        """Returns the text produced by these tokens. "" is a normal answer."""
        parts = []
        for token_id in new_token_ids:
            if token_id in self.skip:
                continue
            self.token_ids.append(token_id)
            prefix = self._decode(self.token_ids[self.prefix_offset:self.read_offset])
            whole = self._decode(self.token_ids[self.prefix_offset:])
            if whole.endswith("�"):  # mid-character: wait for the rest of its bytes
                continue
            self.prefix_offset, self.read_offset = self.read_offset, len(self.token_ids)
            parts.append(whole[len(prefix):])
        return "".join(parts)

    def flush(self) -> str:
        """Emit whatever is still held back. A sequence can stop (on max_tokens) partway through a
        character, and the complete text before that half-character must not be thrown away."""
        prefix = self._decode(self.token_ids[self.prefix_offset:self.read_offset])
        whole = self._decode(self.token_ids[self.prefix_offset:])
        self.prefix_offset, self.read_offset = self.read_offset, len(self.token_ids)
        return whole[len(prefix):].rstrip("�")  # the truncated character itself is unrecoverable
