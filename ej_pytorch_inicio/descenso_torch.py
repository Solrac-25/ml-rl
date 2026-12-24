import torch

x = torch.tensor([1.0, 2.0, 3.0, 4.0 ])
y = torch.tensor([1.0, 4.0, 7.0, 10.0])

w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

z = (w * x) + b
a = z - y 
L = torch.mean(a ** 2)

L.backward()        # Saca la derivada

print(f"El grad de w es: {w.grad}")     # como el P_w
print(f"El grad de b es: {b.grad}")     # Como el P_b