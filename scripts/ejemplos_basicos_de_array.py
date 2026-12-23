import numpy as np

precios = np.array([2.0, 3.5, 1.0])    # esto es un float 
unidades = np.array([4, 1, 10])             #esto es un int

print(precios.shape)    # devuelve el numero de elementos del array
print(precios.dtype)    # devuelve el tipo de dato que tiene el array
print(unidades.dtype)   #devuelve el tipo de dato de unidades con este comprobamos que el anterior no es el mismo

print(precios * unidades)           # multiplica los arrays deben de tener el mismo numero de elementos sino no compila
print(np.dot(precios, unidades))    # multiplica los vectores y suma sus valores para sacar el escalar

comun = np.array(precios * unidades)
print(comun.dtype)                  # devuelve un float porque coje el valor mas comun de los dos arrays 


a = np.array([1, 2, 3])
b = np.array([0.5, 2, 1])

print(f"a = {a.shape} b = {b.shape} c = {(a * b).shape}")
print(f"a = {a.dtype} b = {b.dtype} c = {(a * b).dtype}")