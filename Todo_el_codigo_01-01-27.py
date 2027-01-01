#--------------------------------------------
#Ejercicio_1_fundamentos
#--------------------------------------------
import numpy as np
import torch    # solo es necesario para la segunda parte (PyTorch), para la de NumPy no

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

#--------------------------------------------
#Ejercicio_2_fundamentos
#--------------------------------------------
import numpy as np

celsius = np.array([10.0, 20.0, 30.0])
fahrenheit = celsius * 1.8 + 32 # esto multiplicara y sumara a cada elemento individualmente
media_fahrenheit = np.mean(fahrenheit)    #np.mean calcula el promedio de los numeros que le das como parametros

print(F"El array de numeros traspasados a fahrenheit es: {fahrenheit} y su media es: {media_fahrenheit}")

"""
Un poco de teoria si intentas multiplicar dos listas normales en Python te da TypeError:
coso = [1, 2]
cosero = [2, 1]
print (coso * cosero)
eso de ahí fallaría al ejecutar

en cambio numpy si que deja multiplicar y hacer operaciones con vectores:

Operación	    Qué hace	                                                Resultado si p = np.array([2.0, 5.0, 3.0])
p * 10	        Multiplica el número a cada elemento	                    [20., 50., 30.]
p + 1	        Igual, sumando	                                            [3., 6., 4.]
p - q, p * q	Opera posición con posición	                                con q = np.array([1.0, 2.0, 3.0]): [1., 3., 0.] y [2., 10., 9.]
p ** 2	        Eleva cada elemento al cuadrado	                            [4., 25., 9.]
np.mean(p)	    Suma todo y divide entre cuántos hay; devuelve un número	3.333...
"""

#--------------------------------------------
#Ejercicio_1_calculo_y_derivadas
#--------------------------------------------
import numpy as np

# ejercicio para comprobar la derivada, formula: derivada ≈ (L(w + h) - L(w)) / h

x = np.array([1.0, 2.0, 3.0, 4.0 ])
y = np.array([1.0, 4.0, 7.0, 10.0])

w = 0
b = 0
h = 0.001       # cuanto se mueve el parametro para medir la derivada numerica
tasa = 0.001    # tasa de aprendizaje: cuanto se avanza al actualizar

z = (w * x) + b
a = z - y

L = np.mean(a ** 2)
P_w = np.mean(2 * x * a)
P_b = np.mean(2 * a)
P_w_num = (np.mean((((w + h) * x + b) - y) ** 2) - L) / h       # con esto no se entrena solo es para entender como va una derivada por dentro 
P_b_num = (np.mean(((w * x + (b + h)) - y) ** 2) - L) / h       # es para comprobar que no has hecho mal tu formula de derivada
print(f"La pendiente_w_numerico es {P_w_num} y la pendiente_b_numerico es {P_b_num}")    # derivadas aproximadas (numericas)
print(f"La pendiente_w es {P_w} y la pendiente_b es {P_b}")    # derivadas con la formula: han de parecerse

w = w - (tasa * P_w)
b = b - (tasa * P_b)

#--------------------------------------------
#Ejercicio_2_calculo_y_derivadas
#--------------------------------------------
import numpy as np

# ejercicio calculando error simple funcion loss y derivadas con actualizaciones 
# de pesos en un bucle 1000 veces para ver su afinación

x = np.array([1.0, 2.0, 3.0, 4.0 ])
y = np.array([1.0, 4.0, 7.0, 10.0])

w = 0
b = 0
paso = [0.01, 0.001, 0.1, 0.13] # se prueban distintos pasos para ver cual va mejor no es necesario mas de un paso en este caso

for j in paso:
    w = 0   # se reinician en cada vez que el paso cambia para ver distintos resultados
    b = 0

    for i in range(1001):
        z = (w * x) + b
        a = z - y
        L = np.mean(a ** 2)
        P_w = np.mean(2 * x * a)
        P_b = np.mean(2 * a)
        if (i < 11):
            print(f"El loss en el bucle {i} con el paso {j} es {L}; el weight es {w}; y el bias es {b}")    # imprime los pasos del 0 al 10

        if ((i % 100) == 0):
            print(f"El loss en el bucle {i} con el paso {j} es {L}; el weight es {w}; y el bias es {b}")

        w = w - (j * P_w)
        b = b - (j * P_b)
        
"""
Resultados =
Tasa	En el paso 900	                        Qué pasa
0.001	L = 0,71 · w = 2,30 · b = 0,07	        Va bien, pero muy lento. Aún está lejos, sobre todo b.
0.01	L = 0,0055 · w = 2,94 · b = −1,82	    Avanza bien, pero no ha llegado.
0.1	    L = 0,000…002 · w ≈ 3 · b ≈ −2	        El mejor, con diferencia en este caso.
0.13	L ≈ 10¹²⁵	                            Diverge: no se corrige, va a peor.
"""

#--------------------------------------------
#Ejercicio_3_calculo_y_derivadas
#--------------------------------------------
import numpy as np

# ejercicio calculando error simple funcion loss y derivadas con actualizaciones de pesos
# importante se sabe que es una sola neurona que se repite 4 veces porque solo hay un weight con distintos x 

x = np.array([1.0, 2.0, 3.0, 4.0 ])
y = np.array([1.0, 4.0, 7.0, 10.0])

w = 0       # peso inicial 
b = 0       # bias inicial
paso = 0.1

z = w * x + b   # han de ser un array de 4 numeros porque hay 4 salidas
a = z - y       # han de ser un array de 4 numeros porque hay 4 salidas
L = np.mean(a ** 2)

P_w = np.mean(2 * a * x)               # la derivada/pendiente de weight
P_b = np.mean(2 * a)                   # la derivada/pendiente de bias

print(f"Valores antes de la primera vuelta: z= {z}; a= {a}; Loss= {L}; \nPendiente de weight= {P_w} Pendiente de bias= {P_b}\n")

#nuevos pesos del primer paso

w = w - (paso * P_w)
b = b - (paso * P_b)

z = w * x + b
a = z - y   
L = np.mean(a ** 2)

P_w = np.mean(2 * a * x)           
P_b = np.mean(2 * a)

print(f"Valores de la primera vuelta: z= {z}; a= {a}; Loss= {L}; \nPendiente de weight= {P_w} Pendiente de bias= {P_b}")


#--------------------------------------------
#Ejercicio_1_inicio_pytorch
#--------------------------------------------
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

#--------------------------------------------
#Ejercicio_2_inicio_pytorch
#--------------------------------------------
import torch

w = torch.tensor(1.0, requires_grad=True)
h = 0.1


for i in range(1, 5):
    L = (w - 5) **2
    L.backward()

    with torch.no_grad():
        w -= h * w.grad

    print(f"Tensores sin olvidar resetear: {w:.2f}; el grad del weight: {w.grad:.2f}")
    w.grad.zero_()    # resetea el grad ya que lo vuelves a calcular en cada bucle y si no lo haces se acumula


w = torch.tensor(1.0, requires_grad=True)
for i in range(1, 5):
    L = (w - 5) **2
    L.backward()

    with torch.no_grad():   # esto lo que hace es que no apunte el calculo en el registro para backward
        w -= h * w.grad

    print(f"Tensores olvidando resetear: {w:.2f}; el grad del weight: {w.grad:.2f}")
   

#--------------------------------------------
#Ejercicio_3_inicio_pytorch
#--------------------------------------------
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

    L.backward()    # se sacan los gradientes desde L hacia atras dL/dw y dL/db en este caso
    
                          # detalle de python si quieres que solo se vean 2 decimales haz el :.2f como aqui->
    print(f"Valores de w: {w:.2f}; b:{b:.2f}; L= {L:.2f};") # imprime los valores y el :.2f hace que se redondee a solo dos decimales
    print(f"El valor del gradiente de w: {w.grad:.2f} y el gradiente de b: {b.grad:.2f}\n") 
    # b se ha de acercar a -2 y w a 3 en 4 pasos no se acerca mucho pero si se hacen mas se van acercando 

    with torch.no_grad():
        w -= h * w.grad     # actualizando los pesos fuera de grad para que no los meta en su log
        b -= h * b.grad

    w.grad.zero_()      # se resetean ambos valores para que no se acumule y de fallos
    b.grad.zero_()   

#--------------------------------------------
#Ejercicio_1_redes_neuronales_multi_capa
#--------------------------------------------
import torch 

x = torch.tensor([1, -2, 3])
w = torch.tensor([[2, 1, -1], [1, -1, 1]])
b = torch.tensor([1, -3])
# el orden de multiplicacion importa porque las filas de la izquierda son las neuronas y sus columnas han de coincidir con el numero de datos de la derecha
z = (w @ x) + b # @ multiplica cada fila por x y suma: de [[2, -2, -3], [1, 2, 3]] sale [-3, 6]; al sumar b queda z = [-2, 3]
h = torch.relu(z)

print(z.shape, x.shape,h.shape)
print(f"Valores de z= {z} y valores de h= {h}")


#--------------------------------------------
#Ejercicio_2_redes_neuronales_multi_capa
#--------------------------------------------
import torch

x_1 = torch.tensor([3, 1])
x_2 = torch.tensor([2, 5])  # se prueban dos x

w_1 = torch.tensor([[2, -1], [1, 1]]) # 4 parametros en w_1, con dos [] para indicar las dos neuronas
b_1 = torch.tensor([-1, -6])          # 2 parametros en b_1
w_2 = torch.tensor([[3, -2]])         # 2 parametros en w_2, con otro [] para decirle que es de 1 neurona shape([1, 2])
b_2 = torch.tensor([1])               # 1 parametro en b_2
# en total la red tiene 9 parametros si se le hiciesen 1000 ejemplos seguiria teniendo 9 solo se repetirian las entradas de 2 en 2
z_1 = (w_1 @ x_1) + b_1
h_1 = torch.relu(z_1)
y_pred_1 = (w_2 @ h_1) + b_2

print(f"Los valores de la primera vuelta son: z= {z_1}; h= {h_1}; y={y_pred_1}")

z_2 = (w_1 @ x_2) + b_1
h_2 = torch.relu(z_2)
y_pred_2 = (w_2 @ h_2) + b_2

print(f"Los valores del segundo input son: z= {z_2}; h= {h_2}; y= {y_pred_2}")

#--------------------------------------------
#Ejercicio_3_redes_neuronales_multi_capa
#--------------------------------------------
import torch

# una sola funcion sirve para 2 y 3 neuronas: las operaciones son las mismas y las formas salen de los tensores

def prediccion(x, w1, w2, b1, b2) -> torch.Tensor:  # funcion con una red de dos capas
    z = (w1 @ x) + b1
    h = torch.relu(z)
    y = (w2  @ h) + b2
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
new_b_1 = torch.tensor([-1, -6, -2])

print(prediccion(x_1, w_1, w_2, b_1, b_2))
print(prediccion(x_2, w_1, w_2, b_1, b_2))

print(prediccion(x_1, new_w_1, new_w_2, new_b_1, b_2))
print(prediccion(x_2, new_w_1, new_w_2, new_b_1, b_2))


#--------------------------------------------
#Ejercicio_4_redes_neuronales_multi_capa
#--------------------------------------------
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

