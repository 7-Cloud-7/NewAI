"""Paso 5 de la fase 2: pide al modelo que continúe un texto.

    py -3 generar.py "Había una vez"
    py -3 generar.py "La capital de Francia es" --temperatura 0.3
"""
import argparse
from pathlib import Path

import torch

from modelo import GPT, Config
from tokenizador import FIN, Tokenizador

DATOS = Path(__file__).resolve().parent.parent / "datos" / "fase2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inicio", nargs="?", default="El")
    ap.add_argument("--tokens", type=int, default=150)
    ap.add_argument("--temperatura", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--veces", type=int, default=3)
    a = ap.parse_args()
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizador.cargar(DATOS / "tokenizador.json")
    guardado = torch.load(DATOS / "modelo.pt", map_location=dispositivo)
    modelo = GPT(Config(**guardado["config"])).to(dispositivo)
    modelo.load_state_dict(guardado["modelo"])
    modelo.eval()
    print(f"Modelo del paso {guardado['paso']}, {modelo.parametros() / 1e6:.1f} M parámetros\n")
    for _ in range(a.veces):
        ids = torch.tensor([tok.codificar(a.inicio)], device=dispositivo)
        salida = modelo.generar(ids, a.tokens, a.temperatura, a.top_k, fin=tok.especiales[FIN])
        print(tok.decodificar(salida[0].tolist()).replace(FIN, ""), "\n" + "-" * 60)


if __name__ == "__main__":
    main()
