"""El GPT de la fase 3: el mismo de la fase 2, más grande (unos 124 millones de parámetros).

Solo cambian los tamaños de Config. La explicación de cada pieza sigue valiendo:

Un GPT recibe una secuencia de tokens y, en cada posición, da una puntuación a
cada token posible como siguiente. Entrenarlo es lo mismo que en la fase 1: la
pérdida es la entropía cruzada entre esa predicción y el token que de verdad
venía después. Lo nuevo es la arquitectura, el Transformer:

  tokens -> incrustación -> [bloque] x N -> norma -> puntuaciones
  bloque = x + Atención(Norma(x))  y luego  x + MLP(Norma(x))

La atención deja que cada posición mire a las anteriores y decida cuáles le
importan; el MLP procesa lo que ha reunido. Las sumas "x + ..." (conexiones
residuales) dejan pasar la señal y el gradiente sin perderse aunque haya muchos
bloques. PyTorch solo hace el cálculo y las derivadas, como nuestro Tensor.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocabulario: int = 32768  # fase 2: 8.192
    contexto: int = 1024      # cuántos tokens puede mirar hacia atrás (fase 2: 512)
    dim: int = 768            # tamaño del vector que representa cada token (fase 2: 384)
    capas: int = 14           # fase 2: 6
    cabezas: int = 12         # atenciones en paralelo, cada una de dim/cabezas = 64


class RMSNorm(nn.Module):
    """Reescala cada vector para que su tamaño medio sea 1.

    Sin esto, los números crecen o se encogen capa a capa y el entrenamiento se
    vuelve inestable. Es una versión más simple de LayerNorm que usan Llama y Qwen.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.peso = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        escala = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * escala).type_as(x) * self.peso


def tablas_rope(contexto, dim_cabeza, base=10000.0):
    """RoPE: la posición de cada token se codifica girando sus vectores.

    Cada pareja de números del vector se gira un ángulo que crece con la
    posición, a una velocidad distinta por pareja. Al comparar dos tokens en la
    atención, lo que cuenta es la diferencia de ángulos, es decir, a qué
    distancia están. Así el modelo sabe el orden de las palabras.
    """
    frecuencias = 1.0 / base ** (torch.arange(0, dim_cabeza, 2).float() / dim_cabeza)
    angulos = torch.outer(torch.arange(contexto).float(), frecuencias)
    return angulos.cos(), angulos.sin()


def aplicar_rope(x, cos, sin):
    # x: (lote, cabezas, posiciones, dim_cabeza). Gira cada pareja (x1, x2).
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[: x.shape[2]], sin[: x.shape[2]]
    girado = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return girado.flatten(-2).type_as(x)


class Atencion(nn.Module):
    """Cada token hace una pregunta (q), ofrece una etiqueta (k) y un contenido (v).

    Se compara la pregunta de cada token con las etiquetas de los anteriores;
    cuanto más se parecen, más contenido de ese token recoge. "Causal" significa
    que nunca mira al futuro: al predecir el siguiente token no puede hacer trampa.
    """

    def __init__(self, c):
        super().__init__()
        self.cabezas = c.cabezas
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.salida = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x, cos, sin):
        lote, n, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        q, k, v = (t.view(lote, n, self.cabezas, dim // self.cabezas).transpose(1, 2) for t in (q, k, v))
        q, k = aplicar_rope(q, cos, sin), aplicar_rope(k, cos, sin)
        # softmax(q·kᵀ / √d) · v, con máscara causal. PyTorch usa FlashAttention:
        # el mismo resultado sin guardar la matriz entera de n x n en memoria.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.salida(y.transpose(1, 2).reshape(lote, n, dim))


class MLP(nn.Module):
    """SwiGLU: dos proyecciones, una de ellas hace de "puerta" que deja pasar o no a la otra.

    Funciona mejor que el MLP clásico con relu, por eso lo usan Llama, Qwen y otros.
    """

    def __init__(self, c):
        super().__init__()
        oculta = int(8 * c.dim / 3 / 64 + 0.5) * 64  # mismo nº de parámetros que un MLP de 4x
        self.puerta = nn.Linear(c.dim, oculta, bias=False)
        self.arriba = nn.Linear(c.dim, oculta, bias=False)
        self.abajo = nn.Linear(oculta, c.dim, bias=False)

    def forward(self, x):
        return self.abajo(F.silu(self.puerta(x)) * self.arriba(x))


class Bloque(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norma1, self.atencion = RMSNorm(c.dim), Atencion(c)
        self.norma2, self.mlp = RMSNorm(c.dim), MLP(c)

    def forward(self, x, cos, sin):
        x = x + self.atencion(self.norma1(x), cos, sin)
        return x + self.mlp(self.norma2(x))


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.incrustacion = nn.Embedding(c.vocabulario, c.dim)  # token -> vector
        self.bloques = nn.ModuleList(Bloque(c) for _ in range(c.capas))
        self.norma = RMSNorm(c.dim)
        self.cabeza = nn.Linear(c.dim, c.vocabulario, bias=False)  # vector -> puntuaciones
        # La misma matriz sirve para entrar y salir: ahorra parámetros y suele ir mejor.
        self.cabeza.weight = self.incrustacion.weight
        cos, sin = tablas_rope(c.contexto, c.dim // c.cabezas)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._iniciar)
        # Las capas que suman al camino residual empiezan más pequeñas, para que
        # la suma de muchos bloques no se dispare al principio.
        for nombre, p in self.named_parameters():
            if nombre.endswith(("salida.weight", "abajo.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.capas))

    @staticmethod
    def _iniciar(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def parametros(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, ids, objetivos=None):
        x = self.incrustacion(ids)
        for bloque in self.bloques:
            x = bloque(x, self.cos, self.sin)
        puntuaciones = self.cabeza(self.norma(x))
        if objetivos is None:
            return puntuaciones, None
        perdida = F.cross_entropy(puntuaciones.float().reshape(-1, puntuaciones.size(-1)), objetivos.reshape(-1))
        return puntuaciones, perdida

    @torch.no_grad()
    def generar(self, ids, nuevos, temperatura=0.8, top_k=50, fin=None):
        """Escribe token a token: predice, elige uno al azar según las probabilidades y repite.

        La temperatura controla el riesgo: baja = predecible, alta = creativo y
        con más errores. top_k descarta todo salvo los k tokens más probables.
        """
        for _ in range(nuevos):
            puntuaciones, _ = self(ids[:, -self.config.contexto:])
            p = puntuaciones[:, -1, :].float() / max(temperatura, 1e-5)
            if top_k:
                corte = torch.topk(p, min(top_k, p.size(-1))).values[:, [-1]]
                p[p < corte] = -float("inf")
            siguiente = torch.multinomial(F.softmax(p, dim=-1), 1)
            ids = torch.cat((ids, siguiente), dim=1)
            if fin is not None and siguiente.item() == fin:
                break
        return ids
