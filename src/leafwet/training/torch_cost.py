"""Parameter and FLOP counts of PyTorch networks, for ``BaseModel.cost_info`` (DEC-029).

Imported only by network models (this module imports PyTorch, DEC-026).
"""

import torch
from torch.utils.flop_counter import FlopCounterMode


def count_parameters(network: torch.nn.Module) -> int:
    """Number of trainable scalars of a network.

    Args:
        network: The network.

    Returns:
        Sum of the sizes of its trainable parameters.
    """
    return int(sum(p.numel() for p in network.parameters() if p.requires_grad))


def flops_per_sample(network: torch.nn.Module, example: torch.Tensor) -> int:
    """Floating-point operations of one forward pass, per sample.

    Counted by PyTorch's ``FlopCounterMode`` (matrix products and convolutions, the dominant
    cost; element-wise activations are not counted).

    Args:
        network: The network (evaluated in ``eval`` mode, without gradients).
        example: A batch of inputs with the shape used at prediction time.

    Returns:
        FLOPs of the batch divided by its size.
    """
    was_training = network.training
    network.eval()
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        network(example)
    network.train(was_training)
    return int(counter.get_total_flops() // max(len(example), 1))
