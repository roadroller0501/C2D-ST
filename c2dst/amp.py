"""Mixed-precision helper shared by the ESPnet and WeSpeaker integrations."""
import torch


def native_bf16(device=None) -> bool:
    """``device`` (default: the current CUDA device) is a CUDA GPU with native bfloat16,
    i.e. compute capability 8.0 (Ampere) or newer.  Older GPUs only emulate bf16 (slower
    than fp32), although torch.cuda.is_bf16_supported() reports it.  Used by the ESPnet AMP
    switch and extractor and by the WeSpeaker executor."""
    if device is None:
        if not torch.cuda.is_available():
            return False
        device = torch.cuda.current_device()
    device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
