import torch

x_1 = torch.tensor([3, 1])
x_2 = torch.tensor([2, 5])  # se prueban dos x

w_1 = torch.tensor([[2, -1], [1, 1]]) # 4 parametros en w_1, con dos [] para indicar las dos neuronas
b_1 = torch.tensor([-1, -6])          # 2 parametros en b_1
w_2 = torch.tensor([[3, -2]])         # 2 parametros en w_2, con otro [] para decirle que es de 1 neurona shape([1, 2])
b_2 = torch.tensor([1])               # 1 parametro en b_2
# en total la red tiene 9 parametros si se le hiciesen 1000 ejemplos seguiria teniendo 9 solo se repitirian las entradas de 2 en 2
z_1 = (w_1 @ x_1) + b_1
h_1 = torch.relu(z_1)
y_pred_1 = (w_2 @ h_1) + b_2

print(f"Los valores de la primera vuelta son: z= {z_1}; h= {h_1}; y={y_pred_1}")

z_2 = (w_1 @ x_2) + b_1
h_2 = torch.relu(z_2)
y_pred_2 = (w_2 @ h_2) + b_2

print(f"Los valores del segundo input son: z= {z_2}; h= {h_2}; y= {y_pred_2}")