import torch


def get_device():
    """Return 'cuda' when an NVIDIA GPU is available, otherwise 'cpu'."""
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        return "cuda"
    return "cpu"


device = get_device()
