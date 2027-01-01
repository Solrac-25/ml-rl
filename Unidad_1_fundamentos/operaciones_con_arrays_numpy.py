import numpy as np

celsius = np.array([10.0, 20.0, 30.0])
farenheit = celsius * 1.8 + 32 # esto multiplicara y sumara a cada elemento individualmente
media_farenheit = np.mean(farenheit)    #np.mean calcula el promedio de los numeros que le das como parametros

print(F"El array de numeros traspasados a farenheit es: {farenheit} y su media es: {media_farenheit}")

"""
Un poco de teoria cuando estas multiplicando arrays normales en python te da error de compilacion:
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
