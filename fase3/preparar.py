"""Fase 3, paso 1: consigue los textos, entrena el tokenizador y los convierte en tokens.

Tres fuentes, todas públicas y ya limpiadas:
  - es:     FineWeb2-HQ, páginas en español. Es FineWeb-2 (el de la fase 2)
            quedándose solo con las más informativas, según un clasificador.
  - en:     FineWeb-Edu, páginas en inglés elegidas por su valor educativo.
  - codigo: codeparrot-clean, archivos de Python de GitHub sin duplicados.

Cada fuente se guarda por separado (es.bin, en.bin, codigo.bin, más su parte de
validación), y al entrenar se decide en qué proporción mezclarlas. Así se puede
cambiar la mezcla sin volver a preparar nada.

Se puede cortar en cualquier momento: al volver a ejecutarlo continúa por el
último archivo terminado.

    py -3 preparar.py                  # todo, con las cantidades por defecto
    py -3 preparar.py --solo-tokenizador
    py -3 preparar.py --es 0.2e9 --en 0.1e9 --codigo 0.03e9   # prueba pequeña
"""
import argparse
import gzip
import io
import json
import sys
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

import numpy as np

from tokenizador import FIN, Tokenizador

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
DATOS = RAIZ / "datos" / "fase3"
AGENTE = {"User-Agent": "dataset-fetch"}

FUENTES = {
    "es": {"repo": "epfml/FineWeb2-HQ", "rama": "main", "carpeta": "spa_Latn", "columna": "text"},
    "en": {"repo": "HuggingFaceFW/fineweb-edu", "rama": "main", "carpeta": "sample/10BT", "columna": "text"},
    # La rama refs/convert/parquet es la copia en parquet que Hugging Face hace de cada conjunto.
    "codigo": {"repo": "codeparrot/codeparrot-clean", "rama": "refs/convert/parquet", "carpeta": "default/partial-train",
               "columna": "content"},
}
# Parte del tokenizador que sale de cada fuente: lo mismo que la mezcla de textos.
MUESTRA = {"es": 0.6, "en": 0.3, "codigo": 0.1}


def listar(fuente):
    """Pregunta a Hugging Face qué archivos hay en la carpeta, con su tamaño y su huella."""
    f = FUENTES[fuente]
    rama = urllib.parse.quote(f["rama"], safe="")
    url = f"https://huggingface.co/api/datasets/{f['repo']}/tree/{rama}/{f['carpeta']}?recursive=true"
    archivos = []
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers=AGENTE), timeout=60) as r:
            archivos += json.load(r)
            siguiente = [p for p in r.headers.get("Link", "").split(",") if 'rel="next"' in p]
            url = siguiente[0].split(";")[0].strip(" <>") if siguiente else None
    validos = (".parquet", ".jsonl.gz", ".json.gz", ".jsonl")
    archivos = [a for a in archivos if a.get("type") == "file" and a["path"].endswith(validos)]
    if not archivos:
        raise SystemExit(f"No encuentro archivos de {fuente} en {f['repo']}/{f['carpeta']}")
    return sorted(archivos, key=lambda a: a["path"])


def bajar(fuente, archivo):
    from newai.instalar import descargar  # descarga con reanudación y comprobación de huella

    f = FUENTES[fuente]
    rama = urllib.parse.quote(f["rama"], safe="")
    destino = DATOS / "fuente" / fuente / archivo["path"].replace("/", "_")
    descargar(f"https://huggingface.co/datasets/{f['repo']}/resolve/{rama}/{archivo['path']}", destino,
              archivo["size"], (archivo.get("lfs") or {}).get("oid"))
    return destino


def documentos(fuente, ruta):
    """Lee los textos de un archivo poco a poco, sin cargarlo entero en memoria."""
    columna = FUENTES[fuente]["columna"]
    if ruta.suffix == ".parquet":
        import pyarrow.parquet as pq
        for lote in pq.ParquetFile(ruta).iter_batches(columns=[columna], batch_size=1000):
            yield from (t for t in lote.column(0).to_pylist() if t)
    else:
        abrir = gzip.open if ruta.suffix == ".gz" else open
        with abrir(ruta, "rb") as bruto:
            for linea in io.TextIOWrapper(bruto, encoding="utf-8"):
                if linea.strip():
                    texto = json.loads(linea).get(columna)
                    if texto:
                        yield texto


def entrenar_tokenizador(caracteres, vocabulario):
    trozos = []
    for fuente, parte in MUESTRA.items():
        objetivo, n = caracteres * parte, 0
        for archivo in listar(fuente):
            for d in documentos(fuente, bajar(fuente, archivo)):
                trozos.append(d)
                n += len(d)
                if n >= objetivo:
                    break
            if n >= objetivo:
                break
        print(f"  muestra de {fuente}: {n / 1e6:.0f} millones de caracteres", flush=True)
    inicio = time.time()
    print(f"Entrenando el tokenizador de {vocabulario} tokens…", flush=True)
    tok = Tokenizador.entrenar("\n".join(trozos), vocabulario)
    tok.guardar(DATOS / "tokenizador.json")
    print(f"Listo en {(time.time() - inicio) / 60:.1f} minutos")
    for ejemplo in ("El murciélago desoxirribonucleico comía kiwi en 2026.",
                    "The quick brown fox jumps over the lazy dog.",
                    "def suma(a, b):\n    return a + b"):
        print("  ", tok.ver(ejemplo))
    return tok


def codificar_fuente(tok, fuente, objetivo, validacion):
    """Convierte los textos de una fuente en tokens hasta llegar al objetivo.

    Lleva la cuenta en progreso_<fuente>.json: qué archivos están hechos y
    cuántos tokens hay. Si se cortó a mitad de un archivo, recorta lo que sobra
    y repite ese archivo.
    """
    estado_ruta = DATOS / f"progreso_{fuente}.json"
    estado = json.loads(estado_ruta.read_text()) if estado_ruta.exists() else {"hechos": [], "entrena": 0, "valida": 0}
    salidas = {p: DATOS / f"{fuente}_{p}.bin" for p in ("entrena", "valida")}
    for parte, ruta in salidas.items():  # quitar lo escrito después del último archivo terminado
        if ruta.exists() and ruta.stat().st_size > 2 * estado[parte]:
            with open(ruta, "r+b") as f:
                f.truncate(2 * estado[parte])
    if estado["entrena"] >= objetivo:
        print(f"{fuente}: ya tiene {estado['entrena'] / 1e6:.0f} millones de tokens")
        return
    fin = tok.especiales[FIN]
    for archivo in listar(fuente):
        if archivo["path"] in estado["hechos"]:
            continue
        ruta = bajar(fuente, archivo)
        inicio, tokens_antes = time.time(), estado["entrena"]
        with open(salidas["entrena"], "ab") as fe, open(salidas["valida"], "ab") as fv:
            tampon = []
            for d in documentos(fuente, ruta):
                ids = tok.codificar(d)
                ids.append(fin)
                # Uno de cada 200 documentos va a validación, hasta tener bastante.
                if estado["valida"] < validacion and zlib.crc32(d.encode("utf-8", "replace")) % 200 == 0:
                    np.array(ids, dtype=np.uint16).tofile(fv)
                    estado["valida"] += len(ids)
                    continue
                tampon.extend(ids)
                if len(tampon) > 1 << 22:
                    np.array(tampon, dtype=np.uint16).tofile(fe)
                    estado["entrena"] += len(tampon)
                    tampon = []
                    if estado["entrena"] >= objetivo:
                        break
            if tampon:
                np.array(tampon, dtype=np.uint16).tofile(fe)
                estado["entrena"] += len(tampon)
        estado["hechos"].append(archivo["path"])
        estado_ruta.write_text(json.dumps(estado, indent=1))
        hechos = estado["entrena"] - tokens_antes
        print(f"{fuente}: {archivo['path'].split('/')[-1]} → {hechos / 1e6:.0f} M tokens en "
              f"{time.time() - inicio:.0f} s. Total {estado['entrena'] / 1e6:.0f} de {objetivo / 1e6:.0f} M",
              flush=True)
        if estado["entrena"] >= objetivo:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--es", type=float, default=1.5e9, help="tokens de español")
    ap.add_argument("--en", type=float, default=0.75e9, help="tokens de inglés")
    ap.add_argument("--codigo", type=float, default=0.25e9, help="tokens de código")
    ap.add_argument("--vocabulario", type=int, default=32768)
    ap.add_argument("--muestra", type=float, default=100e6, help="caracteres para entrenar el tokenizador")
    ap.add_argument("--validacion", type=float, default=2e6, help="tokens de validación por fuente")
    ap.add_argument("--solo-tokenizador", action="store_true")
    a = ap.parse_args()
    DATOS.mkdir(parents=True, exist_ok=True)

    inicio = time.time()
    ruta_tok = DATOS / "tokenizador.json"
    tok = Tokenizador.cargar(ruta_tok) if ruta_tok.exists() else entrenar_tokenizador(a.muestra, a.vocabulario)
    if a.solo_tokenizador:
        return
    for fuente, objetivo in (("es", a.es), ("en", a.en), ("codigo", a.codigo)):
        codificar_fuente(tok, fuente, objetivo, a.validacion)
    print(f"Todo listo en {(time.time() - inicio) / 3600:.1f} horas.")
    for fuente in FUENTES:
        e = DATOS / f"{fuente}_entrena.bin"
        if e.exists():
            print(f"  {fuente}: {e.stat().st_size / 2e6:.0f} millones de tokens")


if __name__ == "__main__":
    main()
