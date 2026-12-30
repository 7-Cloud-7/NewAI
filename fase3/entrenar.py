"""Fase 3, paso 2: preentrena el modelo de 124M con los textos de preparar.py.

Es el bucle de la fase 2 con tres novedades:
  - Mezcla de fuentes: cada fila del lote sale de español, inglés o código
    según unas proporciones (por defecto 60 %, 30 % y 10 %).
  - Acumulación de gradientes: en la gráfica caben 8 filas a la vez, pero
    aprender con lotes grandes es más estable. Se calculan 64 tandas de 8 y se
    suman sus gradientes antes de corregir: un paso ve medio millón de tokens.
  - Sesiones: el entrenamiento dura muchas horas. Se para con Ctrl+C o con
    --horas, guarda, y al volver a ejecutarlo sigue donde lo dejó.

    py -3 entrenar.py                 # empieza o continúa
    py -3 entrenar.py --horas 8       # entrena 8 horas y para (para dejarlo de noche)
"""
import argparse
import csv
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

from comun import preparar_compilador

preparar_compilador()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from modelo import GPT, Config  # noqa: E402
from tokenizador import FIN, Tokenizador  # noqa: E402

DATOS = Path(__file__).resolve().parent.parent / "datos" / "fase3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=2.5e9, help="tokens de entrenamiento en total")
    ap.add_argument("--mezcla", default="es=0.6,en=0.3,codigo=0.1")
    ap.add_argument("--lote", type=int, default=8, help="filas que caben a la vez en la gráfica")
    ap.add_argument("--acumular", type=int, default=64, help="tandas que se suman antes de cada corrección")
    ap.add_argument("--ritmo", type=float, default=6e-4, help="ritmo de aprendizaje máximo")
    ap.add_argument("--cada", type=int, default=50, help="cada cuántos pasos evaluar y guardar")
    ap.add_argument("--horas", type=float, default=0, help="parar tras estas horas (0 = hasta el final)")
    ap.add_argument("--sin-compilar", action="store_true")
    # Tamaño del modelo. Por defecto, el de la fase 3 (124 M). La fase 6 usa
    # --dim 1024 --capas 24 --cabezas 16 --carpeta fase6 (unos 340 M).
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--capas", type=int, default=14)
    ap.add_argument("--cabezas", type=int, default=12)
    ap.add_argument("--carpeta", default="fase3", help="dónde guardar modelo.pt y registro.csv (en datos/)")
    # coseno: el ritmo baja poco a poco desde el principio (fase 3).
    # wsd: sube, se mantiene alto y solo baja en el último 20 %. Permite cambiar
    # --tokens a mitad (alargar o acortar) mientras no haya empezado la bajada.
    ap.add_argument("--calendario", choices=("coseno", "wsd"), default="coseno")
    ap.add_argument("--bajada", type=float, default=0.2, help="parte final en la que baja el ritmo (wsd)")
    a = ap.parse_args()

    assert torch.cuda.is_available(), "La fase 3 necesita la gráfica"
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = Tokenizador.cargar(DATOS / "tokenizador.json")
    c = Config(vocabulario=tok.tamano, dim=a.dim, capas=a.capas, cabezas=a.cabezas)
    salida = DATOS.parent / a.carpeta  # los textos se leen siempre de datos/fase3
    salida.mkdir(parents=True, exist_ok=True)

    mezcla = {k: float(v) for k, v in (p.split("=") for p in a.mezcla.split(","))}
    entrena = {k: np.memmap(DATOS / f"{k}_entrena.bin", dtype=np.uint16, mode="r") for k in mezcla}
    valida = {k: np.memmap(DATOS / f"{k}_valida.bin", dtype=np.uint16, mode="r") for k in mezcla
              if (DATOS / f"{k}_valida.bin").exists() and (DATOS / f"{k}_valida.bin").stat().st_size > 4 * c.contexto}
    nombres = list(mezcla)
    pesos = torch.tensor([mezcla[k] for k in nombres])

    def lote(fuentes, de_donde=None):
        # Cada fila elige fuente según la mezcla y luego un trozo al azar de esa fuente.
        elegidas = [de_donde] * a.lote if de_donde else [nombres[i] for i in torch.multinomial(pesos, a.lote, True)]
        filas = []
        for k in elegidas:
            i = int(torch.randint(len(fuentes[k]) - c.contexto - 1, (1,)))
            filas.append(torch.from_numpy(fuentes[k][i:i + c.contexto + 1].astype(np.int64)))
        t = torch.stack(filas).pin_memory().cuda(non_blocking=True)
        return t[:, :-1], t[:, 1:]

    torch.manual_seed(int(time.time()))  # al continuar, que no repita los mismos trozos
    modelo = GPT(c).cuda()
    grupos = [{"params": [p for p in modelo.parameters() if p.dim() >= 2], "weight_decay": 0.1},
              {"params": [p for p in modelo.parameters() if p.dim() < 2], "weight_decay": 0.0}]
    optimizador = torch.optim.AdamW(grupos, lr=a.ritmo, betas=(0.9, 0.95), fused=True)
    tokens_paso = a.lote * a.acumular * c.contexto
    pasos = int(a.tokens // tokens_paso)
    paso0 = 0
    punto = salida / "modelo.pt"
    if punto.exists():
        guardado = torch.load(punto, map_location="cuda")
        modelo.load_state_dict(guardado["modelo"])
        optimizador.load_state_dict(guardado["optimizador"])
        paso0 = guardado["paso"]
        print(f"Continuando desde el paso {paso0} de {pasos}")
    rapido = modelo if a.sin_compilar else torch.compile(modelo)

    print(f"Modelo de {modelo.parametros() / 1e6:.0f} millones de parámetros")
    for k in nombres:
        print(f"  {k}: {len(entrena[k]) / 1e6:.0f} M tokens disponibles, {mezcla[k]:.0%} de la mezcla")
    print(f"{pasos} pasos de {tokens_paso / 1e6:.2f} M tokens = {pasos * tokens_paso / 1e9:.2f} mil millones de tokens")

    calentar = max(1, pasos // 50)

    def ritmo(paso):
        if paso < calentar:
            return a.ritmo * (paso + 1) / calentar
        if a.calendario == "wsd":
            inicio_bajada = pasos * (1 - a.bajada)
            if paso < inicio_bajada:
                return a.ritmo
            return a.ritmo * (1 - 0.9 * min(1.0, (paso - inicio_bajada) / max(1, pasos - inicio_bajada)))
        avance = min(1.0, (paso - calentar) / max(1, pasos - calentar))
        return a.ritmo * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * avance)))

    @torch.no_grad()
    def evaluar():
        rapido.eval()
        resultado = {}
        for k in valida:
            perdidas = []
            for _ in range(10):
                x, y = lote(valida, k)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    perdidas.append(rapido(x, y)[1].item())
            resultado[k] = sum(perdidas) / len(perdidas)
        rapido.train()
        return resultado

    def muestra(inicio):
        modelo.eval()
        ids = torch.tensor([tok.codificar(inicio)], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = modelo.generar(ids, 50, fin=tok.especiales[FIN])
        modelo.train()
        return tok.decodificar(ids[0].tolist()).replace("\n", " ")

    def guardar(paso):
        temporal = punto.with_suffix(".tmp")
        torch.save({"modelo": modelo.state_dict(), "optimizador": optimizador.state_dict(),
                    "paso": paso, "config": asdict(c)}, temporal)
        os.replace(temporal, punto)  # si se corta a mitad, el modelo anterior sigue intacto

    registro = salida / "registro.csv"
    nuevo = not registro.exists()
    limite = time.time() + a.horas * 3600 if a.horas else float("inf")
    with open(registro, "a", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        if nuevo:
            escritor.writerow(["paso", "tokens", "perdida_entrena"] + [f"valida_{k}" for k in nombres]
                              + ["tokens_s", "ritmo"])
        reloj, suma, cuenta, paso = time.time(), 0.0, 0, paso0
        try:
            for paso in range(paso0, pasos):
                for g in optimizador.param_groups:
                    g["lr"] = ritmo(paso)
                for _ in range(a.acumular):
                    x, y = lote(entrena)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, perdida = rapido(x, y)
                    (perdida / a.acumular).backward()  # los gradientes se van sumando
                    suma += perdida.item() / a.acumular
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
                optimizador.step()
                optimizador.zero_grad(set_to_none=True)
                cuenta += 1

                final = paso + 1 == pasos or time.time() > limite
                if (paso + 1) % a.cada == 0 or final:
                    velocidad = cuenta * tokens_paso / (time.time() - reloj)
                    pv = evaluar()
                    restante = (pasos - paso - 1) * tokens_paso / velocidad / 3600
                    texto_v = ", ".join(f"{k} {v:.3f}" for k, v in pv.items())
                    print(f"paso {paso + 1:5d}/{pasos} | pérdida {suma / cuenta:.3f} | valida: {texto_v} | "
                          f"{velocidad / 1000:.1f} mil tokens/s | quedan {restante:.1f} h", flush=True)
                    print(f"   «{muestra('La capital de España es')}»", flush=True)
                    escritor.writerow([paso + 1, (paso + 1) * tokens_paso, round(suma / cuenta, 4)]
                                      + [round(pv.get(k, float("nan")), 4) for k in nombres]
                                      + [round(velocidad), ritmo(paso)])
                    f.flush()
                    guardar(paso + 1)
                    reloj, suma, cuenta = time.time(), 0.0, 0
                    if final:
                        break
        except KeyboardInterrupt:
            print("\nParado a mano. Guardando…")
            guardar(paso)  # el paso a medias no cuenta: se repite al continuar
    print(f"Guardado en {punto}. Para continuar: py -3 entrenar.py")


if __name__ == "__main__":
    main()
