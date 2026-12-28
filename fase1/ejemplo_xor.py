"""Ejemplo 1: una red aprende XOR con el motor de números sueltos.

XOR da 1 cuando exactamente una de las dos entradas es 1. Es el ejemplo clásico
de algo que una sola neurona no puede aprender y una red con una capa oculta sí.

    python ejemplo_xor.py
"""
import random

from red_valor import Red

random.seed(1)
datos = [([0.0, 0.0], -1.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], -1.0)]  # -1 = falso, 1 = verdadero
red = Red(2, [8, 1])
print(f"La red tiene {len(red.parametros())} parámetros, todos al azar.")

for paso in range(201):
    # 1. Predicción y 2. pérdida: el error al cuadrado medio.
    perdida = sum((red(x) - y) ** 2 for x, y in datos) * (1 / len(datos))
    # 3. Gradientes. Se ponen a cero antes, porque atras() los acumula.
    for p in red.parametros():
        p.grad = 0.0
    perdida.atras()
    # 4. Descenso del gradiente: un pasito cuesta abajo.
    for p in red.parametros():
        p.dato -= 0.1 * p.grad
    if paso % 40 == 0:
        print(f"paso {paso:3d}  pérdida {perdida.dato:.4f}")

for x, y in datos:
    print(f"{x} -> {red(x).dato:+.2f}  (correcto: {y:+.0f})")
