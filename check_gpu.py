import torch

try:
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    print(f"Compute Capability: {torch.cuda.get_device_capability(0)}")
    
    # Attempt a small math operation on the GPU
    x = torch.randn(1).cuda()
    print("SUCCESS: Your RTX 5060 Ti is processing tensors!")
    
except Exception as e:
    print(f"ERROR: Something went wrong: {e}")