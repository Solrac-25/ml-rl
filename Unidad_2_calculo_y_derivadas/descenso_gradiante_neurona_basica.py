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
