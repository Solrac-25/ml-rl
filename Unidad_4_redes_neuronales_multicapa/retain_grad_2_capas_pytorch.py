import torch

# introducción de retain_grad() con un ejemplo
a = torch.tensor (2.0, requires_grad=True)

m = 3 * a 
m.retain_grad() # esto le dice torch que guarde tambien la derivada de m para verla luego

s = m ** 2
s.backward()

print(f"Grad de m = {m.grad};")     # ds/dm = 2·6 = 12
print(f"Grad de a = {a.grad};")     # ds/da = 12·3 = 36

# ejercicio practico:

# datos de la red
x = torch.tensor(-1.0)  # un unico dato de entrada

w_1 = torch.tensor(-2.0, requires_grad=True)
b_1 = torch.tensor(1.0, requires_grad=True)

w_2 = torch.tensor(-1.0, requires_grad=True)
b_2 = torch.tensor(4.0, requires_grad=True)

y = torch.tensor(3.0)

# calculos de la red
z1 = (w_1 * x) + b_1
z1.retain_grad()    # guardamos el grad de z1

h = torch.relu(z1)
h.retain_grad()     # guardamos el grad de h

z2 = (w_2 * h) + b_2
z2.retain_grad()    # guardamos el grad de z2

L = (z2 - y) ** 2
L.backward()

print(f"Los grad obtenidos de w1= {w_1.grad}; w2= {w_2.grad}; b1= {b_1.grad}; b2= {b_2.grad}")
print(f"Los grad finales obtenidos z1= {z1.grad}; h= {h.grad}; z2= {z2.grad};")
