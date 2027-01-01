import torch

# funciones
# lo suyo seria solo una pero pongo dos para que se aprecie la diferencia(y por que empece ha hacerlo asiy me he dado cuenta ahora)
def prediccion_2_neuronas(x, w1, w2, b1, b2) -> torch.Tensor:  # funcion con la red de 2 neuronas
    z = (w1 @ x) + b1
    h = torch.relu(z)
    y = (w2  @ h) + b2
    print(f"Formas de z={z.shape}; h= {h.shape}; y={y.shape}")
    return y

def prediccion_3_neuronas(x, w1, w2, b1, b2) -> torch.Tensor:   # funcion con la red de 2 neuronas
    z = (w1 @ x) + b1
    h = torch.relu(z)
    y = (w2 @ h) + b2
    print(f"Formas de z={z.shape}; h= {h.shape}; y={y.shape}")
    return y

# datos
x_1 = torch.tensor([3, 1])
x_2 = torch.tensor([2, 5])  

w_1 = torch.tensor([[2, -1], [1, 1]])
w_2 = torch.tensor([[3, -2]])
new_w_1 = torch.tensor([[2, -1], [1, 1], [0, 1]])
new_w_2 = torch.tensor([[3, -2, 4]])

b_1 = torch.tensor([-1, -6])         
b_2 = torch.tensor([1])
new_b_1 = torch.tensor(([-1, -6, -2]))

print(prediccion_2_neuronas(x_1, w_1, w_2, b_1, b_2))
print(prediccion_2_neuronas(x_2, w_1, w_2, b_1, b_2))

print(prediccion_3_neuronas(x_1, new_w_1, new_w_2, new_b_1, b_2))
print(prediccion_3_neuronas(x_2, new_w_1, new_w_2, new_b_1, b_2))
