"""Prueba el modelo de la fase 3: escribe el principio de un texto y el modelo lo continúa.

Usa la última copia guardada (datos/fase3/modelo.pt), aunque el entrenamiento
no haya terminado: así se ve cómo va aprendiendo. Todavía no conversa; solo
continúa textos (conversar llega en la fase 4).

    py -3 generar.py                                   # modo interactivo: escribe y pulsa Enter
    py -3 generar.py "La capital de Francia es"        # una sola vez
    py -3 generar.py "def suma(a, b):" --temperatura 0.3
"""
import argparse
from pathlib import Path

import torch

from modelo import GPT, Config
from tokenizador import FIN, Tokenizador

DATOS = Path(__file__).resolve().parent.parent / "datos" / "fase3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inicio", nargs="?", help="principio del texto; sin él, modo interactivo")
    ap.add_argument("--tokens", type=int, default=120, help="cuántos tokens escribir")
    ap.add_argument("--temperatura", type=float, default=0.8, help="baja = prudente, alta = creativo")
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--veces", type=int, default=2, help="cuántas versiones escribir")
    a = ap.parse_args()

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizador.cargar(DATOS / "tokenizador.json")
    guardado = torch.load(DATOS / "modelo.pt", map_location="cpu")
    modelo = GPT(Config(**guardado["config"]))
    modelo.load_state_dict(guardado["modelo"])
    del guardado  # el estado del optimizador no hace falta para escribir
    modelo = modelo.to(dispositivo).eval()
    print(f"Modelo de {modelo.parametros() / 1e6:.0f} M parámetros, en {dispositivo}")

    def escribir(inicio):
        for _ in range(a.veces):
            ids = torch.tensor([tok.codificar(inicio)], device=dispositivo)
            with torch.autocast(dispositivo, dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
                salida = modelo.generar(ids, a.tokens, a.temperatura, a.top_k, fin=tok.especiales[FIN])
            print(tok.decodificar(salida[0].tolist()).replace(FIN, ""), "\n" + "-" * 60, flush=True)

    if a.inicio:
        escribir(a.inicio)
        return
    print("Escribe el principio de un texto y pulsa Enter. Para salir, deja la línea vacía.\n")
    while inicio := input("> ").strip():
        escribir(inicio)


if __name__ == "__main__":
    main()
