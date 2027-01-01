import numpy as np

# ejercicio para comprobar la derivada, formula: derivada ≈ (L(w + h) - L(w)) / h

x = np.array([1.0, 2.0, 3.0, 4.0 ])
y = np.array([1.0, 4.0, 7.0, 10.0])

w = 0
b = 0
h = 0.001   # h es el paso 

z = (w * x) + b
a = z - y

L = np.mean(a ** 2)
P_w = np.mean(2 * x * a)
P_b = np.mean(2 * a)
P_w_num = (np.mean((((w + h) * x + b) - y) ** 2) - L) / h       # con esto no se entrena solo es para entender como va una derivada por dentro 
P_b_num = (np.mean(((w * x + (b + h)) - y) ** 2) - L) / h       # es para comprobar que no has hecho mal tu formula de derivada
print(f"La pendiente_w_numerico es {P_w_num} y la pendiente_b_numerico es {P_b_num}")    # imprime los pesos y bias 
print(f"La pendiente_w es {P_w} y la pendiente_b es {P_b}")

w = w - (h * P_w)
b = b - (h * P_b)
