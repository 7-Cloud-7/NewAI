"""Paso 3 de la fase 2: consigue textos en español y los convierte en tokens.

Descarga un trozo de FineWeb-2 (páginas web en español ya limpiadas, licencia
ODC-By), entrena el tokenizador con una muestra y guarda todo como números de
16 bits en datos/fase2/: entrena.bin (99 %) y valida.bin (1 %). La validación es
texto que el modelo nunca verá al entrenar: sirve para saber si aprende de
verdad o solo memoriza.

    py -3 preparar.py                       # unos 100 millones de tokens
    py -3 preparar.py --texto mi_libro.txt  # o con un texto tuyo
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from tokenizador import FIN, Tokenizador

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
DATOS = RAIZ / "datos" / "fase2"
REPO = "HuggingFaceFW/fineweb-2"
CARPETA_HF = "data/spa_Latn/train"


def documentos_fineweb(max_caracteres):
    from newai.instalar import descargar  # descarga con reanudación y huella, de la fase 1 del chat
    import pyarrow.parquet as pq

    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main/{CARPETA_HF}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-fetch"}), timeout=60) as r:
        archivos = sorted((a for a in json.load(r) if a["path"].endswith(".parquet")), key=lambda a: a["path"])
    a = archivos[0]
    destino = DATOS / "fuente" / a["path"].split("/")[-1]
    print(f"Descargando {a['path']} ({a['size'] / 1e9:.1f} GB)")
    descargar(f"https://huggingface.co/datasets/{REPO}/resolve/main/{a['path']}", destino, a["size"],
              (a.get("lfs") or {}).get("oid"))
    total = 0
    for lote in pq.ParquetFile(destino).iter_batches(columns=["text"], batch_size=2000):
        for texto in lote.column(0).to_pylist():
            yield texto
            total += len(texto)
            if total >= max_caracteres:
                return


def documentos_archivo(ruta):
    # Un texto propio: cada párrafo separado por una línea en blanco es un documento.
    yield from (d for d in Path(ruta).read_text(encoding="utf-8").split("\n\n") if d.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texto", help="usar este archivo en vez de FineWeb-2")
    ap.add_argument("--caracteres", type=float, default=450e6, help="cuánto texto usar (450M ≈ 100M tokens)")
    ap.add_argument("--vocabulario", type=int, default=8192)
    ap.add_argument("--muestra", type=float, default=40e6, help="caracteres para entrenar el tokenizador")
    a = ap.parse_args()
    DATOS.mkdir(parents=True, exist_ok=True)

    docs = list(documentos_archivo(a.texto) if a.texto else documentos_fineweb(a.caracteres))
    print(f"{len(docs):,} documentos, {sum(map(len, docs)) / 1e6:.0f} millones de caracteres".replace(",", "."))

    inicio = time.time()
    muestra, n = [], 0
    for d in docs:
        muestra.append(d)
        n += len(d)
        if n >= a.muestra:
            break
    print("Entrenando el tokenizador…")
    tok = Tokenizador.entrenar("\n".join(muestra), a.vocabulario)
    tok.guardar(DATOS / "tokenizador.json")
    print(f"Tokenizador de {tok.tamano} tokens listo en {time.time() - inicio:.0f} s")
    print("Ejemplo:", tok.ver("El murciélago desoxirribonucleico comía kiwi en 2026."))

    inicio = time.time()
    fin = tok.especiales[FIN]
    corte = max(1, len(docs) // 100)
    for nombre, parte in (("valida", docs[:corte]), ("entrena", docs[corte:])):
        ids = []
        for i, d in enumerate(parte):
            ids.extend(tok.codificar(d))
            ids.append(fin)
            if i % 20000 == 0 and i:
                print(f"  {nombre}: {i:,} documentos".replace(",", "."), flush=True)
        np.array(ids, dtype=np.uint16).tofile(DATOS / f"{nombre}.bin")
        print(f"{nombre}.bin: {len(ids) / 1e6:.1f} millones de tokens")
    caracteres = sum(map(len, docs))
    tokens = (DATOS / "entrena.bin").stat().st_size / 2 + (DATOS / "valida.bin").stat().st_size / 2
    print(f"Codificado en {time.time() - inicio:.0f} s. Cada token equivale a {caracteres / tokens:.1f} caracteres de media.")


if __name__ == "__main__":
    main()
