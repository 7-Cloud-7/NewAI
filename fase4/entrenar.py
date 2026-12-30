"""Fase 4, paso 4: ajuste fino. Enseña al modelo de la fase 3 a responder.

Parte de datos/fase3/modelo_fase3_final.pt (no lo modifica) y guarda el
resultado en datos/fase4/modelo.pt. Lee las filas que prepara preparar.py:
cada fila son 1.025 tokens con varias conversaciones seguidas, y su máscara
(1 = respuesta del asistente, la única parte en la que se mide el error).

    py -3 entrenar.py                 # 1,5 vueltas, unas 3 horas
    py -3 entrenar.py --horas 1       # para y guarda; al relanzarlo sigue
"""
import argparse
import csv
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fase3"))
from comun import preparar_compilador  # noqa: E402

preparar_compilador()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from formato import FASE3, FASE4, cargar_modelo, pregunta, tokenizador_chat  # noqa: E402
from tokenizador import FIN  # noqa: E402

FILA = 1025


def filas(nombre):
    ids = np.memmap(FASE4 / f"{nombre}_ids.bin", dtype=np.uint16, mode="r").reshape(-1, FILA)
    mascara = np.memmap(FASE4 / f"{nombre}_mascara.bin", dtype=np.uint8, mode="r").reshape(-1, FILA)
    return ids, mascara


def error(modelo, ids, mascara):
    """Error medio solo en los tokens marcados (las respuestas del asistente)."""
    x, y = ids[:, :-1], ids[:, 1:].clone()
    y[mascara[:, 1:] == 0] = -100  # -100 = no cuenta
    puntuaciones, _ = modelo(x)
    return F.cross_entropy(puntuaciones.float().reshape(-1, puntuaciones.size(-1)), y.reshape(-1), ignore_index=-100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vueltas", type=float, default=1.5)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--acumular", type=int, default=8, help="64 filas = unos 65.000 tokens por paso")
    ap.add_argument("--ritmo", type=float, default=6e-5, help="10 veces menos que en la fase 3")
    ap.add_argument("--cada", type=int, default=100)
    ap.add_argument("--horas", type=float, default=0)
    ap.add_argument("--sin-compilar", action="store_true")
    a = ap.parse_args()

    assert torch.cuda.is_available(), "La fase 4 necesita la gráfica"
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = tokenizador_chat()
    entrena, entrena_m = filas("entrena")
    valida, valida_m = filas("valida")
    por_paso = a.lote * a.acumular
    pasos = int(len(entrena) * a.vueltas // por_paso)

    punto = FASE4 / "modelo.pt"
    origen = punto if punto.exists() else FASE3 / "modelo_fase3_final.pt"
    modelo, guardado = cargar_modelo(origen, tok)
    grupos = [{"params": [p for p in modelo.parameters() if p.dim() >= 2], "weight_decay": 0.1},
              {"params": [p for p in modelo.parameters() if p.dim() < 2], "weight_decay": 0.0}]
    optimizador = torch.optim.AdamW(grupos, lr=a.ritmo, betas=(0.9, 0.95), fused=True)
    paso0 = 0
    if origen == punto:
        optimizador.load_state_dict(guardado["optimizador"])
        paso0 = guardado["paso"]
        print(f"Continuando desde el paso {paso0} de {pasos}")
    else:
        print(f"Empezando desde {origen.name}")
    del guardado
    rapido = modelo if a.sin_compilar else torch.compile(modelo)
    print(f"{len(entrena)} filas de entrenamiento ({len(entrena) * FILA / 1e6:.0f} M tokens), "
          f"{a.vueltas:g} vueltas = {pasos} pasos de {por_paso} filas")

    # El orden de las filas se baraja igual en cada arranque (semilla fija),
    # así al continuar no se repiten ni se saltan filas.
    orden = np.concatenate([np.random.default_rng(v).permutation(len(entrena))
                            for v in range(math.ceil(a.vueltas) + 1)])
    calentar = max(1, pasos // 30)

    def ritmo(paso):
        if paso < calentar:
            return a.ritmo * (paso + 1) / calentar
        return a.ritmo * 0.5 * (1 + math.cos(math.pi * min(1.0, (paso - calentar) / max(1, pasos - calentar))))

    def a_gpu(m, indices):
        return torch.from_numpy(m[np.sort(indices)].astype(np.int64)).pin_memory().cuda(non_blocking=True)

    @torch.no_grad()
    def evaluar():
        rapido.eval()
        total, n = 0.0, min(len(valida), 160)
        for i in range(0, n, a.lote):
            idx = np.arange(i, min(i + a.lote, n))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total += error(rapido, a_gpu(valida, idx), a_gpu(valida_m, idx)).item() * len(idx)
        rapido.train()
        return total / n

    def responde(texto):
        modelo.eval()
        ids = torch.tensor([pregunta(tok, [{"rol": "user", "texto": texto}])], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            salida = modelo.generar(ids, 80, temperatura=0.7, fin=tok.especiales[FIN])
        modelo.train()
        return tok.decodificar(salida[0, ids.size(1):].tolist()).replace(FIN, "").replace("\n", " ")

    def guardar(paso):
        temporal = punto.with_suffix(".tmp")
        torch.save({"modelo": modelo.state_dict(), "optimizador": optimizador.state_dict(),
                    "paso": paso, "config": asdict(modelo.config)}, temporal)
        os.replace(temporal, punto)

    if paso0 == 0:
        print(f"Antes de ajustar: error en respuestas {evaluar():.3f}")
        print(f"   «{responde('¿Cuál es la capital de Francia?')}»", flush=True)

    limite = time.time() + a.horas * 3600 if a.horas else float("inf")
    registro = FASE4 / "registro.csv"
    nuevo = not registro.exists()
    with open(registro, "a", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        if nuevo:
            escritor.writerow(["paso", "error_entrena", "error_valida", "ritmo"])
        suma, cuenta, reloj, paso = torch.zeros((), device="cuda"), 0, time.time(), paso0
        try:
            for paso in range(paso0, pasos):
                for g in optimizador.param_groups:
                    g["lr"] = ritmo(paso)
                for k in range(a.acumular):
                    inicio = (paso * a.acumular + k) * a.lote
                    idx = orden[inicio:inicio + a.lote]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        perdida = error(rapido, a_gpu(entrena, idx), a_gpu(entrena_m, idx))
                    (perdida / a.acumular).backward()
                    suma += perdida.detach() / a.acumular
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
                optimizador.step()
                optimizador.zero_grad(set_to_none=True)
                cuenta += 1
                final = paso + 1 == pasos or time.time() > limite
                if (paso + 1) % a.cada == 0 or final:
                    v = evaluar()
                    media = suma.item() / cuenta
                    filas_s = cuenta * por_paso / (time.time() - reloj)
                    print(f"paso {paso + 1:5d}/{pasos} | error {media:.3f} | valida {v:.3f} | "
                          f"{filas_s * FILA / 1000:.1f} mil tokens/s", flush=True)
                    print(f"   «{responde('¿Cuál es la capital de Francia?')}»", flush=True)
                    escritor.writerow([paso + 1, round(media, 4), round(v, 4), ritmo(paso)])
                    f.flush()
                    guardar(paso + 1)
                    suma.zero_()
                    cuenta, reloj = 0, time.time()
                    if final:
                        break
        except KeyboardInterrupt:
            print("\nParado a mano. Guardando…")
            guardar(paso)
    print(f"Guardado en {punto}. Para continuar: py -3 entrenar.py")


if __name__ == "__main__":
    main()
