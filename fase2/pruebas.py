"""py -3 -m unittest pruebas"""
import unittest

import torch

from modelo import GPT, Config, aplicar_rope, tablas_rope
from tokenizador import FIN, Tokenizador

TEXTO = ("El perro come carne. La perra come pan. Los perros comen mucho. "
         "¿Quién come? ¡Todos comen! 123 4567 ñandú, camión… 😀\n\n") * 30


class PruebasTokenizador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizador.entrenar(TEXTO, 300, avisar=None)

    def test_ida_y_vuelta_exacta_con_cualquier_texto(self):
        for t in [TEXTO, "texto que nunca vio: Ωmega ✓ «comillas»\ttab", "", " ", FIN + "a" + FIN]:
            self.assertEqual(self.tok.decodificar(self.tok.codificar(t)), t)

    def test_comprime_lo_frecuente(self):
        self.assertLess(len(self.tok.codificar(TEXTO)), len(TEXTO.encode()) / 2)
        self.assertIn(" come", self.tok.ver(" come pan"))

    def test_especial_es_un_solo_token(self):
        ids = self.tok.codificar("a" + FIN)
        self.assertEqual(ids[-1], self.tok.especiales[FIN])
        self.assertEqual(self.tok.tamano, 300)

    def test_guardar_y_cargar(self):
        import os
        import tempfile
        ruta = os.path.join(tempfile.mkdtemp(), "t.json")
        self.tok.guardar(ruta)
        otro = Tokenizador.cargar(ruta)
        self.assertEqual(otro.codificar(TEXTO), self.tok.codificar(TEXTO))


class PruebasModelo(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.c = Config(vocabulario=50, contexto=16, dim=32, capas=2, cabezas=4)
        self.m = GPT(self.c)

    def test_no_mira_al_futuro(self):
        # Cambiar el último token no puede cambiar la predicción de las posiciones anteriores.
        x = torch.randint(50, (1, 16))
        y = x.clone()
        y[0, -1] = (y[0, -1] + 1) % 50
        a, b = self.m(x)[0], self.m(y)[0]
        self.assertTrue(torch.allclose(a[0, :-1], b[0, :-1], atol=1e-5))
        self.assertFalse(torch.allclose(a[0, -1], b[0, -1]))

    def test_rope_conserva_tamano_y_depende_de_la_distancia(self):
        cos, sin = tablas_rope(16, 8)
        q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
        def en(t, pos):
            return aplicar_rope(t.expand(1, 1, 16, 8), cos, sin)[0, 0, pos]
        self.assertAlmostEqual(en(q, 5).norm().item(), q.norm().item(), places=4)
        self.assertAlmostEqual((en(q, 7) @ en(k, 3)).item(), (en(q, 10) @ en(k, 6)).item(), places=4)

    def test_aprende_una_secuencia(self):
        # Si no puede memorizar un solo ejemplo, algo está roto.
        x = torch.randint(50, (2, 17))
        opt = torch.optim.AdamW(self.m.parameters(), lr=1e-2)
        for _ in range(150):
            _, perdida = self.m(x[:, :-1], x[:, 1:])
            opt.zero_grad()
            perdida.backward()
            opt.step()
        self.assertLess(perdida.item(), 0.05)
        salida = self.m.generar(x[:1, :1], 15, temperatura=0.01)
        self.assertEqual(salida.shape, (1, 16))


if __name__ == "__main__":
    unittest.main()
