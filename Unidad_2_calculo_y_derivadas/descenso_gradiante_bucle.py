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
            print(f"El loss en el bucle {i} con el paso {j} es {L}; el weight es {w}; y el bias es {b}")    # imprime los pesos y bias de los 10 primeros pasos 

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