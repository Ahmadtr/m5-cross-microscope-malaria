import os, torch
print("alloc conf:", repr(os.environ.get("PYTORCH_CUDA_ALLOC_CONF")))
x = torch.zeros(10, device="cuda"); print("cuda alloc ok", x.sum().item())
