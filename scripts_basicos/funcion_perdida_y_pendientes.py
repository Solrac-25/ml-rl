# 0. Valores iniciales
x = 2.0        # entrada
w = 0.0        # peso inicial
b = 0.0        # bias inicial
paso = 0.01    # tasa de aprendizaje escoges tu la que quieras
y = 10.0       # objetivo

# Inicia el paso de entrenamiento
# 1. Predicción
prediccion = (w * x) + b

# 2. Error simple (tu variable 'a')
a = prediccion - y

# 3. Loss
loss = a ** 2 # el error elevado a la 2 para que de positivo

# 4. Pendientes (derivadas) una por cada valor excepto el input
pendiente_w = 2 * a * x
pendiente_b = 2 * a
# si el numero es positivo hay que restar al w/b
# si es negativo se suma se ve en la actualizacion abajo

print(f"peso antes del paso: {w} y su pendiente {pendiente_b} \nbias antes del paso: {b} y su pendiente {pendiente_b}")
# 5. Actualizar valores
w = w - (paso * pendiente_w)
b = b - (paso * pendiente_b)

print(f"peso antes del paso: {w} \nbias despues del paso: {b} ")
print(f"El nuevo loss antiguo es : {loss} y el nuevo es : {(((w * x) + b) - y) ** 2}")
# en el loss se ve el cambio y commo se acerca al 0 que es perfecto y como se updatean el w y b
