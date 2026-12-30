"""Fase 6: preentrenar el modelo grande (unos 340 M parámetros).

Es el mismo programa de la fase 3 (fase3/entrenar.py) con otro tamaño y otros
ajustes. Lee los mismos textos (datos/fase3/*.bin) y guarda en datos/fase6.

    py -3 entrenar.py --horas 8        # una noche; al relanzarlo continúa
    py -3 entrenar.py --tokens 2.5e9   # cambiar la meta (antes de que empiece la bajada final)

Cualquier opción de fase3/entrenar.py se puede añadir y manda sobre estas.
"""
import runpy
import sys
from pathlib import Path

FASE3 = Path(__file__).resolve().parent.parent / "fase3"
AJUSTES = [
    "--dim", "1024", "--capas", "24", "--cabezas", "16",  # 337 M parámetros
    "--carpeta", "fase6",
    # Lote 2: con 4 el entrenamiento real llega a 11,9 GB y se desborda a la RAM (muy lento).
    "--lote", "2", "--acumular", "256",  # 2 x 256 x 1024 = 524.288 tokens por paso
    "--ritmo", "3e-4",                   # más bajo que en la fase 3: los modelos grandes lo necesitan
    "--calendario", "wsd",               # ritmo constante y bajada solo al final
    "--tokens", "3.4e9",
    "--cada", "25",                      # evaluar y guardar cada 25 pasos (unos 30 minutos)
]

if __name__ == "__main__":
    sys.path.insert(0, str(FASE3))
    sys.argv = [str(FASE3 / "entrenar.py"), *AJUSTES, *sys.argv[1:]]
    runpy.run_path(str(FASE3 / "entrenar.py"), run_name="__main__")
