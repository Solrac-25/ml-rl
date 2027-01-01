import torch

w = torch.tensor(1.0, requires_grad=True)
h = 0.1


for i in range(1, 5):
    L = (w - 5) **2
    L.backward()

    with torch.no_grad():
        w -= h * w.grad

    print(f"Tensores sin olvidar resetear: {w:.2f}; el grad del weight: {w.grad:.2f}")
    w.grad.zero_()    # resetea el grad ya que lo vuelves a calcular en cada bucle y sino lo haces se acumula


w = torch.tensor(1.0, requires_grad=True)
for i in range(1, 5):
    L = (w - 5) **2
    L.backward()

    with torch.no_grad():   # esto lo que hace es que no apunte el calculo en el registro para backward
        w -= h * w.grad

    print(f"Tensores olvidando resetear: {w:.2f}; el grad del weight: {w.grad:.2f}")
   