"""Paso 4 de la fase 2: entrena el GPT con los tokens de preparar.py.

Es el mismo bucle de la fase 1 (predecir, medir, gradientes, corregir), con los
trucos que usan los modelos grandes:
  - AdamW: cada peso ajusta su propio ritmo según cómo han ido sus gradientes.
  - Calentamiento y bajada del ritmo: empezar suave, aprender rápido y afinar al final.
  - bfloat16: números de 16 bits en vez de 32; la RTX 3060 calcula mucho más rápido así.
  - Recorte del gradiente: si un paso sale disparatado, se limita.
  - torch.compile: junta las cientos de órdenes pequeñas de cada paso en unas
    pocas. En la RTX 3060 pasó de 88 mil a 166 mil tokens/s (ver velocidad.py).

    py -3 entrenar.py              # unos 10-20 minutos en la RTX 3060
    py -3 entrenar.py --seguir     # continúa donde se quedó
"""
import argparse
import csv
import importlib.util
import math
import os
import time
from dataclasses import asdict
from pathlib import Path


def _compilador_de_c():
    """torch.compile necesita un compilador de C. triton-windows trae uno pequeño
    (TinyCC), pero si se instaló solo para el usuario no lo encuentra solo:
    se lo indicamos antes de importar torch."""
    if os.name != "nt" or "CC" in os.environ:
        return
    spec = importlib.util.find_spec("triton")
    if spec and spec.origin:
        tcc = Path(spec.origin).parent / "runtime" / "tcc" / "tcc.exe"
        if tcc.exists():
            os.environ["CC"] = str(tcc)


_compilador_de_c()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from modelo import GPT, Config  # noqa: E402
from tokenizador import FIN, Tokenizador  # noqa: E402

DATOS = Path(__file__).resolve().parent.parent / "datos" / "fase2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasos", type=int, default=6000)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--ritmo", type=float, default=2e-3, help="ritmo de aprendizaje máximo")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--capas", type=int, default=6)
    ap.add_argument("--cabezas", type=int, default=6)
    ap.add_argument("--contexto", type=int, default=512)
    ap.add_argument("--cada", type=int, default=250, help="cada cuántos pasos evaluar y guardar")
    ap.add_argument("--seguir", action="store_true")
    ap.add_argument("--sin-compilar", action="store_true", help="no usar torch.compile (arranca antes, va más lento)")
    a = ap.parse_args()

    torch.manual_seed(0)
    gpu = torch.cuda.is_available()
    dispositivo = "cuda" if gpu else "cpu"
    if not gpu:
        print("AVISO: no se detecta la gráfica; entrenando en el procesador, muchísimo más lento.")
    tipo = torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True  # productos de matrices más rápidos en tarjetas Ampere

    tok = Tokenizador.cargar(DATOS / "tokenizador.json")
    entrena = np.memmap(DATOS / "entrena.bin", dtype=np.uint16, mode="r")
    valida = np.memmap(DATOS / "valida.bin", dtype=np.uint16, mode="r")
    c = Config(tok.tamano, a.contexto, a.dim, a.capas, a.cabezas)

    def lote(datos):
        # Trozos al azar del texto. El objetivo es el mismo trozo desplazado un
        # token: en cada posición, el modelo debe adivinar el siguiente.
        inicio = torch.randint(len(datos) - c.contexto - 1, (a.lote,))
        x = torch.stack([torch.from_numpy(datos[i:i + c.contexto].astype(np.int64)) for i in inicio])
        y = torch.stack([torch.from_numpy(datos[i + 1:i + 1 + c.contexto].astype(np.int64)) for i in inicio])
        return x.to(dispositivo, non_blocking=True), y.to(dispositivo, non_blocking=True)

    modelo = GPT(c).to(dispositivo)
    # El decaimiento de pesos (empujarlos un poco hacia 0) solo se aplica a las
    # matrices; las normas no lo necesitan.
    grupos = [{"params": [p for p in modelo.parameters() if p.dim() >= 2], "weight_decay": 0.1},
              {"params": [p for p in modelo.parameters() if p.dim() < 2], "weight_decay": 0.0}]
    optimizador = torch.optim.AdamW(grupos, lr=a.ritmo, betas=(0.9, 0.95), fused=gpu)
    paso0 = 0
    punto = DATOS / "modelo.pt"
    if a.seguir and punto.exists():
        guardado = torch.load(punto, map_location=dispositivo)
        modelo.load_state_dict(guardado["modelo"])
        optimizador.load_state_dict(guardado["optimizador"])
        paso0 = guardado["paso"]
        print(f"Continuando desde el paso {paso0}")

    # El modelo compilado comparte los pesos con el original: entrenamos con el
    # compilado (rápido) y guardamos y generamos texto con el original.
    rapido = modelo
    if gpu and not a.sin_compilar:
        try:
            import triton  # noqa: F401
            rapido = torch.compile(modelo)
            print("torch.compile activado: los primeros pasos tardan unos 30 s mientras compila")
        except ImportError:
            print("AVISO: falta triton-windows; entreno sin torch.compile (más lento)")

    tokens_paso = a.lote * c.contexto
    print(f"Modelo de {modelo.parametros() / 1e6:.1f} millones de parámetros, en {dispositivo} con {tipo}")
    print(f"Datos: {len(entrena) / 1e6:.0f} M tokens. Entrenamiento: {a.pasos * tokens_paso / 1e6:.0f} M tokens "
          f"({a.pasos * tokens_paso / len(entrena):.1f} pasadas)")

    def ritmo(paso):
        calentar = 200
        if paso < calentar:
            return a.ritmo * (paso + 1) / calentar
        avance = (paso - calentar) / max(1, a.pasos - calentar)
        return a.ritmo * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(avance, 1.0))))

    @torch.no_grad()
    def evaluar():
        modelo.eval()
        perdidas = []
        for _ in range(20):
            x, y = lote(valida)
            with torch.autocast(dispositivo, dtype=tipo, enabled=tipo != torch.float32):
                perdidas.append(rapido(x, y)[1].item())
        modelo.train()
        return sum(perdidas) / len(perdidas)

    def muestra():
        modelo.eval()
        inicio = torch.tensor([tok.codificar("El")], device=dispositivo)
        with torch.autocast(dispositivo, dtype=tipo, enabled=tipo != torch.float32):
            ids = modelo.generar(inicio, 60, fin=tok.especiales[FIN])
        modelo.train()
        return tok.decodificar(ids[0].tolist()).replace("\n", " ")

    registro = DATOS / "registro.csv"
    nuevo = not (a.seguir and registro.exists())
    with open(registro, "w" if nuevo else "a", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        if nuevo:
            escritor.writerow(["paso", "perdida_entrena", "perdida_valida", "tokens_s", "segundos"])
        reloj, comienzo, suma, cuenta = time.time(), time.time(), 0.0, 0
        for paso in range(paso0, a.pasos):
            for g in optimizador.param_groups:
                g["lr"] = ritmo(paso)
            x, y = lote(entrena)
            with torch.autocast(dispositivo, dtype=tipo, enabled=tipo != torch.float32):
                _, perdida = rapido(x, y)
            optimizador.zero_grad(set_to_none=True)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optimizador.step()
            suma, cuenta = suma + perdida.item(), cuenta + 1

            if (paso + 1) % a.cada == 0 or paso + 1 == a.pasos:
                velocidad = cuenta * tokens_paso / (time.time() - reloj)
                pv = evaluar()
                memoria = f", {torch.cuda.max_memory_allocated() / 1e9:.1f} GB de gráfica" if gpu else ""
                print(f"paso {paso + 1:5d} | pérdida {suma / cuenta:.3f} entrena, {pv:.3f} valida | "
                      f"{velocidad / 1000:.0f} mil tokens/s{memoria}", flush=True)
                print(f"   «{muestra()}»", flush=True)
                escritor.writerow([paso + 1, round(suma / cuenta, 4), round(pv, 4), round(velocidad),
                                   round(time.time() - comienzo)])
                f.flush()
                torch.save({"modelo": modelo.state_dict(), "optimizador": optimizador.state_dict(),
                            "paso": paso + 1, "config": asdict(c)}, punto)
                reloj, suma, cuenta = time.time(), 0.0, 0
    print(f"Listo en {(time.time() - comienzo) / 60:.1f} minutos. Modelo guardado en {punto}")


if __name__ == "__main__":
    main()
