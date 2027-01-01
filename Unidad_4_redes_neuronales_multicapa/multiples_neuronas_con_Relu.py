import torch 

x = torch.tensor([1, -2, 3])
w = torch.tensor([[2, 1, -1], [1, -1, 1]])
b = torch.tensor([1, -3])
# el orden de multiplicacion importa porque coje el n de filas (neuronas) del num de la izquierda y el n de datos del de la derecha
z = (w @ x) + b # @ hace que ademas de multiplicar los tensores sume sus valores en vez de ([2, -2, -3], [1, 2, 3]) da ([-3], 6)
h = torch.relu(z)

print(z.shape, x.shape,h.shape)
print(f"Valores de z= {z} y valores de h= {h}")
