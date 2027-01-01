import numpy as np
import torch    # para el segundo ejercicio es necesario en el primero no lo es

# ejercicio de meter inputs a una neurona formula = z= w * x + b

x   = np.array([2.0, 1.0, 4.0])
w   = np.array([0.5, -2.0, 1.5])
b   = 3.0
z = np.dot(x, w) + b

print("Datos del ej1 sobre numpy:")
print(z, w.shape, w.dtype)
print()


# ejercicio de inputs pero con pytorch

x_torch = torch.tensor([2.0, 1.0, 4.0])
w_torch = torch.tensor([0.5, -2.0, 1.5])
b_torch = 3.0
z_torch = torch.dot(x_torch, w_torch) + b_torch

print("Datos del ej1 sobre pytorch:")
print(x_torch.shape, x_torch.dtype, z_torch, z_torch.item(), z_torch.device)

