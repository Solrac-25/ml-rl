import torch

x = torch.tensor([1.0, 2.0, 3.0, 4.0])
y = torch.tensor([1.0, 4.0, 7.0, 10.0])

w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
h = 0.1

for i in range(1, 5):
    z = (w * x) + b
    a = z - y
    L = torch.mean(a ** 2)  # este valor es solo uno por lo que se saca la media de todos los valores

    L.backward()    # se sacan los gradiantes desde L hacia atras dl/dw y dl/db en este caso
    
                          # detalle de python si quieres que solo se vean 2 decimales haz el :.2f como aqui->
    print(f"Valores de w: {w:.2f}; b:{b:.2f}; L= {L:.2f};") # imprimelos valores y el :.2f hace que se redondee a solo dos decimales
    print(f"El valor del gradiante de w: {w.grad:.2f} y el gradiante de b: {b.grad:.2f}\n") 
    # b se ha de acercar a -2 y w a 3 en 4 pasos no se acerca mucho pero si se hacen mas se van acercando 

    with torch.no_grad():
        w -= h * w.grad     # actualizando los pesos fuera de grad para que no los meta en su log
        b -= h * b.grad

    w.grad.zero_()      # se resetean ambos valores para que no se acumule y de fallos
    b.grad.zero_()

