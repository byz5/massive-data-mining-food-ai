import torch


def drop_text(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    """Apply per-sample modality dropout to text features."""
    if not training or p <= 0:
        return x
    keep = (torch.rand(x.shape[0], device=x.device) >= p).to(x.dtype)
    return x * keep.view(-1, *([1] * (x.dim() - 1)))
