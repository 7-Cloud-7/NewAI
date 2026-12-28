"""Prueba: ¿aprende más por token el optimizador Muon que AdamW?

Entrena dos veces el modelo pequeño de la fase 2 desde cero, con los mismos
datos, en el mismo orden, la misma semilla y el mismo número de pasos.
Lo único que cambia es el optimizador. Al final compara la pérdida de validación.

No toca datos/fase2/modelo.pt: los modelos de la prueba no se guardan.

    py -3 prueba_muon.py                 # 3000 pasos cada uno, unos 15 min en total
    py -3 prueba_muon.py --pasos 500     # prueba corta

Qué hace Muon (idea en una frase): AdamW corrige cada número de una matriz por
separado; Muon mira la corrección de la matriz entera y la "ortogonaliza", es
decir, la reparte para que empuje con la misma fuerza en todas las direcciones
y no solo en las dos o tres que dominan. Así cada paso aprende más cosas a la vez.
Solo se usa en las matrices de dentro de los bloques; la tabla de tokens y las
normas siguen con AdamW (así lo hacen sus autores).
"""
import argparse
import math
import time

import entrenar as _e  # noqa: F401  (fija el compilador de C antes de importar torch)
import numpy as np
import torch

from modelo import GPT, Config
from tokenizador import Tokenizador

DATOS = _e.DATOS


def ortogonalizar(G, pasos=5):
    """Newton-Schulz: aproxima la matriz "ortogonal" más cercana a G sin hacer una SVD.

    Cinco multiplicaciones de matrices que empujan todos los valores singulares hacia 1.
    Los coeficientes son los de Keller Jordan (autor de Muon).
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    alta = X.size(0) > X.size(1)
    if alta:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(pasos):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if alta:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momento=0.95):
        super().__init__(params, dict(lr=lr, momento=momento))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                estado = self.state[p]
                if "m" not in estado:
                    estado["m"] = torch.zeros_like(p.grad)
                m = estado["m"]
                m.lerp_(p.grad, 1 - g["momento"])
                direccion = p.grad.lerp(m, g["momento"])  # momento de Nesterov
                d = ortogonalizar(direccion)
                escala = max(1, p.size(0) / p.size(1)) ** 0.5
                p.add_(d.type_as(p), alpha=-g["lr"] * escala)


def entrenar(nombre, a, c, entrena, valida, dispositivo):
    torch.manual_seed(0)
    modelo = GPT(c).to(dispositivo)
    if nombre == "AdamW":
        grupos = [{"params": [p for p in modelo.parameters() if p.dim() >= 2], "weight_decay": 0.1},
                  {"params": [p for p in modelo.parameters() if p.dim() < 2], "weight_decay": 0.0}]
        optimizadores = [torch.optim.AdamW(grupos, lr=a.ritmo, betas=(0.9, 0.95), fused=dispositivo == "cuda")]
    else:
        matrices = [p for n, p in modelo.bloques.named_parameters() if p.dim() == 2]
        resto = [p for p in modelo.parameters() if not any(p is q for q in matrices)]
        optimizadores = [Muon(matrices, lr=a.ritmo_muon),
                         torch.optim.AdamW(resto, lr=a.ritmo, betas=(0.9, 0.95), weight_decay=0.0)]
    for o in optimizadores:
        for g in o.param_groups:
            g["base"] = g["lr"]
    rapido = torch.compile(modelo) if dispositivo == "cuda" and not a.sin_compilar else modelo

    # Mismos trozos de texto, en el mismo orden, para los dos.
    gen = torch.Generator().manual_seed(1)

    def lote(datos, n, g):
        inicio = torch.randint(len(datos) - c.contexto - 1, (n,), generator=g)
        x = torch.stack([torch.from_numpy(datos[i:i + c.contexto + 1].astype(np.int64)) for i in inicio])
        x = x.to(dispositivo, non_blocking=True)
        return x[:, :-1], x[:, 1:]

    def evaluar():
        modelo.eval()
        g = torch.Generator().manual_seed(2)  # siempre los mismos trozos de validación
        total = 0.0
        with torch.no_grad():
            for _ in range(a.evaluar):
                x, y = lote(valida, a.lote, g)
                with torch.autocast(dispositivo, dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
                    total += rapido(x, y)[1].item()
        modelo.train()
        return total / a.evaluar

    calentar = max(1, a.pasos // 20)
    curva, t0 = [], time.time()
    for paso in range(1, a.pasos + 1):
        f = paso / calentar if paso <= calentar else 0.1 + 0.45 * (1 + math.cos(math.pi * (paso - calentar) / (a.pasos - calentar)))
        for o in optimizadores:
            for g in o.param_groups:
                g["lr"] = g["base"] * f
        x, y = lote(entrena, a.lote, gen)
        with torch.autocast(dispositivo, dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
            _, perdida = rapido(x, y)
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        for o in optimizadores:
            o.step()
            o.zero_grad(set_to_none=True)
        if paso % a.cada == 0 or paso == a.pasos:
            v = evaluar()
            curva.append((paso, v))
            print(f"{nombre:5s} paso {paso:5d}/{a.pasos} | valida {v:.3f} | {time.time() - t0:5.0f} s", flush=True)
    return curva, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasos", type=int, default=3000)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--ritmo", type=float, default=2e-3, help="AdamW (y tabla de tokens con Muon)")
    ap.add_argument("--ritmo_muon", type=float, default=0.02)
    ap.add_argument("--cada", type=int, default=250)
    ap.add_argument("--evaluar", type=int, default=40, help="lotes de validación por evaluación")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--capas", type=int, default=6)
    ap.add_argument("--cabezas", type=int, default=6)
    ap.add_argument("--contexto", type=int, default=512)
    ap.add_argument("--sin-compilar", action="store_true")
    a = ap.parse_args()

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = Tokenizador.cargar(DATOS / "tokenizador.json")
    entrena = np.memmap(DATOS / "entrena.bin", dtype=np.uint16, mode="r")
    valida = np.memmap(DATOS / "valida.bin", dtype=np.uint16, mode="r")
    c = Config(tok.tamano, a.contexto, a.dim, a.capas, a.cabezas)
    tokens = a.pasos * a.lote * a.contexto
    print(f"Modelo de {GPT(c).parametros() / 1e6:.1f} M parámetros, {a.pasos} pasos, "
          f"{tokens / 1e6:.0f} M tokens cada uno, en {dispositivo}\n")

    resultados = {n: entrenar(n, a, c, entrena, valida, dispositivo) for n in ("AdamW", "Muon")}

    print("\nPérdida de validación (más baja = mejor)")
    print(" paso |  AdamW |  Muon  | diferencia")
    for (p, va), (_, vm) in zip(resultados["AdamW"][0], resultados["Muon"][0]):
        print(f"{p:5d} | {va:6.3f} | {vm:6.3f} | {vm - va:+.3f}")
    fa, fm = resultados["AdamW"][0][-1][1], resultados["Muon"][0][-1][1]
    # ¿En qué paso alcanzó Muon la pérdida final de AdamW? (ahorro de tokens)
    alcanza = next((p for p, v in resultados["Muon"][0] if v <= fa), None)
    print(f"\nTiempo: AdamW {resultados['AdamW'][1]:.0f} s, Muon {resultados['Muon'][1]:.0f} s")
    if alcanza:
        print(f"Muon llegó a la pérdida final de AdamW ({fa:.3f}) en el paso {alcanza} de {a.pasos}"
              f" (con un {100 * (1 - alcanza / a.pasos):.0f} % menos de tokens).")
    else:
        print(f"Muon no llegó a la pérdida final de AdamW ({fa:.3f}); terminó en {fm:.3f}.")


if __name__ == "__main__":
    main()
