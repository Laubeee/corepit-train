import torch

def to_local_average_midi(activation, neighborhood, midi_values):
    """
    find the weighted average cents near the argmax bin
    inspired by https://github.com/marl/crepe/blob/c49e92e6f468716c9e3651c737d8920faa8c0498/crepe/core.py#L95C1-L119C63

    activations: raw activations ([Batch,Time],Classes)
    neighborhood: number of neighbors to include in local average on both sides
    midi_values: midi values corresponding to each output class
    """
    DEV = activation.device
    if activation.ndim > 2:
        activation = activation.reshape((-1, activation.shape[-1]))  # make 2D
    center_indices = activation.argmax(axis=-1)
    starts = torch.maximum(torch.tensor(0, device=DEV), center_indices - neighborhood)  # fmax
    ends = torch.minimum(torch.tensor(activation.shape[-1], device=DEV), center_indices + neighborhood + 1)  # fmin
    
    r = torch.arange(activation.shape[-1], device=DEV)  # Range array for the length of outputs
    mask = (r >= starts.unsqueeze(-1)) & (r < ends.unsqueeze(-1))  # Broadcasting magic to give us the mask of places
    masked_activations = activation * mask
    return (masked_activations * midi_values).sum(axis=-1) / (masked_activations).sum(axis=-1)
