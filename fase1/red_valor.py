"""Paso 2: neuronas, capas y una red pequeña hechas con Valor."""
import random

from valor import Valor


class Neurona:
    """Suma ponderada de las entradas más un sesgo, pasada por una función no lineal.

    Sin la parte no lineal (tanh), apilar capas equivaldría a una sola capa:
    la red solo podría aprender líneas rectas.
    """

    def __init__(self, entradas, lineal=False):
        self.pesos = [Valor(random.uniform(-1, 1)) for _ in range(entradas)]
        self.sesgo = Valor(0.0)
        self.lineal = lineal

    def __call__(self, x):
        suma = sum((w * xi for w, xi in zip(self.pesos, x)), self.sesgo)
        return suma if self.lineal else suma.tanh()

    def parametros(self):
        return self.pesos + [self.sesgo]


class Capa:
    def __init__(self, entradas, salidas, lineal=False):
        self.neuronas = [Neurona(entradas, lineal) for _ in range(salidas)]

    def __call__(self, x):
        return [n(x) for n in self.neuronas]

    def parametros(self):
        return [p for n in self.neuronas for p in n.parametros()]


class Red:
    """Varias capas seguidas. Red(2, [8, 8, 1]): 2 entradas, dos capas de 8 y 1 salida."""

    def __init__(self, entradas, tamanos):
        dims = [entradas] + tamanos
        self.capas = [Capa(dims[i], dims[i + 1], lineal=(i == len(tamanos) - 1)) for i in range(len(tamanos))]

    def __call__(self, x):
        for capa in self.capas:
            x = capa(x)
        return x[0] if len(x) == 1 else x

    def parametros(self):
        return [p for c in self.capas for p in c.parametros()]
