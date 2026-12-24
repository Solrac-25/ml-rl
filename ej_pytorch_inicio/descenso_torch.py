import torch

w = torch.tensor(2.0, requires_grad=True)
L = (3 * w - 1) ** 2   # L = 25, y queda apuntado cómo se obtuvo
L.backward()           # calcula la derivada
print(w.grad)          # tensor(30.)