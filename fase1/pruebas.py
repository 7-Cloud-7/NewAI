"""Comprueba que las derivadas son correctas comparándolas con el método lento.

La derivada numérica: (f(x + h) - f(x - h)) / 2h con h pequeño. Es lenta pero
casi imposible de equivocar, así que sirve para vigilar a la rápida.

    python -m unittest pruebas
"""
import math
import unittest

import numpy as np

from tensor import Tensor
from valor import Valor


class PruebasValor(unittest.TestCase):
    def test_derivadas_coinciden_con_las_numericas(self):
        def f(a, b):
            c = a * b + a ** 2 - b / (a + 3)
            return (c.tanh() * 2 + c.relu() + (a * 0.1).exp() + (b + 5).log()) * c

        a, b = Valor(1.5), Valor(-0.7)
        f(a, b).atras()
        h = 1e-6
        da = (f(Valor(1.5 + h), Valor(-0.7)).dato - f(Valor(1.5 - h), Valor(-0.7)).dato) / (2 * h)
        db = (f(Valor(1.5), Valor(-0.7 + h)).dato - f(Valor(1.5), Valor(-0.7 - h)).dato) / (2 * h)
        self.assertAlmostEqual(a.grad, da, places=5)
        self.assertAlmostEqual(b.grad, db, places=5)

    def test_un_valor_usado_dos_veces_suma_sus_gradientes(self):
        a = Valor(3.0)
        (a * a).atras()  # d(a²)/da = 2a
        self.assertEqual(a.grad, 6.0)

    def test_grafos_profundos_no_rompen(self):
        a = Valor(1.0)
        x = a
        for _ in range(5000):
            x = x * 1.0
        x.atras()
        self.assertEqual(a.grad, 1.0)

    def test_xor_aprende(self):
        import random
        from red_valor import Red
        random.seed(1)
        datos = [([0., 0.], -1.), ([0., 1.], 1.), ([1., 0.], 1.), ([1., 1.], -1.)]
        red = Red(2, [8, 1])
        for _ in range(200):
            perdida = sum((red(x) - y) ** 2 for x, y in datos) * 0.25
            for p in red.parametros():
                p.grad = 0.0
            perdida.atras()
            for p in red.parametros():
                p.dato -= 0.1 * p.grad
        self.assertTrue(all(math.copysign(1, red(x).dato) == y for x, y in datos))


class PruebasTensor(unittest.TestCase):
    def test_derivadas_de_una_red_coinciden_con_las_numericas(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(5, 4))
        etiquetas = np.array([0, 2, 1, 2, 0])
        pesos = [rng.normal(size=s) for s in [(4, 6), (6,), (6, 3), (1, 3)]]

        def perdida(valores):
            w1, b1, w2, b2 = valores
            return (((Tensor(x) @ w1 + b1).relu() * 1.5) @ w2 + b2).entropia_cruzada(etiquetas)

        tensores = [Tensor(p, requiere_grad=True) for p in pesos]
        perdida(tensores).atras()
        h = 1e-3
        for t, p in zip(tensores, pesos):
            for i in np.ndindex(p.shape):
                mas, menos = [q.copy() for q in pesos], [q.copy() for q in pesos]
                k = next(j for j, q in enumerate(pesos) if q is p)
                mas[k][i] += h
                menos[k][i] -= h
                numerica = (float(perdida([Tensor(q) for q in mas]).dato)
                            - float(perdida([Tensor(q) for q in menos]).dato)) / (2 * h)
                self.assertAlmostEqual(float(t.grad[i]), numerica, places=2)


if __name__ == "__main__":
    unittest.main()
