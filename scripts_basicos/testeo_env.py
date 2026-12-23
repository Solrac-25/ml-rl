import sys
import numpy as np
import gymnasium as gym
import torch

print(f"Python: {sys.version.split()[0]}")
print(f"NumPy: {np.__version__}")
print(f"Gymnasium: {gym.__version__}")
print(f"PyTorch: {torch.__version__}")

print(f"Versión CUDA de PyTorch: {torch.version.cuda}")

cuda_disponible = torch.cuda.is_available()
print(f"¿Ve la GPU?: {cuda_disponible}")

if cuda_disponible:
    print(f"Nombre de la GPU: {torch.cuda.get_device_name(0)}")
    
    dispositivo:str = torch.device("cuda:0")
    
    a = torch.tensor([2.0, 4.0, 6.0], device=dispositivo)
    b = torch.tensor([10.0, 20.0, 30.0], device=dispositivo)
    
    resultado_gpu = (a * b) + 1
    
    resultado_cpu = resultado_gpu.cpu().numpy()
    print(f"Resultado traído de la GPU a CPU: {resultado_cpu}")
else:
    print("No se detectó ninguna GPU compatible con CUDA.")
