import torch
from torch import nn
import torch.nn.functional as F

from illm.utils.context import get_context


class Embedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        setattr(self.weight, "weight_loader", self.weight_loader)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        return F.embedding(x, self.weight)


class LMHead(Embedding):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        """Dispatch for model calls."""
        return self.chunked_forward(x)

    def chunked_forward(self, x: torch.Tensor):
        """Project only rows that need output tokens. Empty selections are valid."""
        context = get_context()
        if context.is_prefill:
            # Intermediate chunks update K/V but produce no output token.
            sample_indices = context.sample_indices
            if sample_indices is None:
                raise RuntimeError("prefill context is missing sample indices")
            x = x[sample_indices].contiguous()
        return F.linear(x, self.weight)
