"""Fase 4, paso 2: descarga conversaciones públicas y las convierte en filas para entrenar.

    py -3 preparar.py --explorar     # solo enseña qué hay en cada fuente (no descarga)
    py -3 preparar.py                # descarga, filtra y prepara (unos 30 min)

Fuentes (todas con licencias libres):
  - en: HuggingFaceTB/smol-smoltalk, 460.000 conversaciones en inglés pensadas
        para modelos pequeños (con ellas se hizo SmolLM2-135M-Instruct). Apache 2.0.
  - es: los conjuntos en español de VillanovaAI (Multi-SFT), sin los de seguridad.

Filtros:
  - Fuera los conjuntos de seguridad y cualquier respuesta que sea una negativa
    («no puedo ayudarte con eso», «as an AI language model»…): NewAI no se niega.
  - Fuera las conversaciones que no caben en 1.025 tokens.

Salida en datos/fase4: entrena_ids.bin, entrena_mascara.bin y lo mismo para
valida (1 de cada 100 conversaciones). Cada fila tiene 1.025 tokens con varias
conversaciones seguidas; lo que sobra al final de una fila se rellena con
<|fin|> y máscara 0.
"""
import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from formato import FASE4, conversacion, tokenizador_chat  # noqa: E402
from tokenizador import FIN  # noqa: E402

FILA = 1025
AGENTE = {"User-Agent": "dataset-fetch"}
API = "https://huggingface.co/api/datasets"
# Cada fuente: repos (o un autor, para buscar sus repos) y qué rutas de archivo valen.
FUENTES = {
    "en": {"repos": ["HuggingFaceTB/smol-smoltalk"], "incluir": r"(^|/)train", "tokens": 80e6},
    # De Multi-SFT solo los conjuntos de texto: el resto son preguntas sobre imágenes
    # (sin la imagen no tienen sentido), exámenes o texto web suelto.
    "es": {"autor": "VillanovaAI", "incluir": r"(^|[/_.\-])(es|spa|spanish|es_ES)([/_.\-]|$)", "tokens": 200e6,
           "nombres": r"dialogues|smoltalk_summarize|smol_rewrite|persona-hub|persona-if|mentores|^multi-math$|"
                      r"flan|niv2|(^|-)p3$|sciriff|rag-multilingual|tablegpt"},
}
FUERA = re.compile(r"safety|advbench|red.?team|refus|harm|jailbreak|toxic|"
                   r"(^|[/_.\-])(test|validation|val|eval)([/_.\-]|$)", re.I)
NEGATIVAS = re.compile(
    r"(no puedo (ayudarte|ayudar|proporcionar|cumplir|realizar|generar|crear|asistir)|"
    r"lo siento, (pero )?no (puedo|es posible)|como (modelo|asistente|ia) de (lenguaje|inteligencia artificial)|"
    r"no me es posible|no estoy (autorizado|programado)|"
    r"i can(no|')t (help|assist|provide|comply|fulfill)|i'?m (sorry|afraid),? but i can|"
    r"as an ai( language model)?|i am not able to (help|assist|provide)|i won'?t be able to)", re.I)


def pedir(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENTE), timeout=60) as r:
        return json.load(r), r.headers.get("Link", "")


def repos(fuente):
    f = FUENTES[fuente]
    if "repos" in f:
        return f["repos"]
    lista, _ = pedir(f"{API}?author={f['autor']}&limit=500")
    nombres = re.compile(f.get("nombres", ""), re.I)
    return sorted(d["id"] for d in lista if not FUERA.search(d["id"]) and nombres.search(d["id"].split("/")[1]))


def archivos(repo):
    url = f"{API}/{repo}/tree/main?recursive=true"
    todos = []
    while url:
        parte, enlace = pedir(url)
        todos += parte
        siguiente = [p for p in enlace.split(",") if 'rel="next"' in p]
        url = siguiente[0].split(";")[0].strip(" <>") if siguiente else None
    return [a for a in todos if a.get("type") == "file" and a["path"].endswith((".parquet", ".jsonl", ".json", ".jsonl.gz"))]


def elegidos(fuente):
    patron = re.compile(FUENTES[fuente]["incluir"], re.I)
    for repo in repos(fuente):
        for a in archivos(repo):
            if FUERA.search(a["path"]):
                continue
            # En smol-smoltalk basta con 'train'; en Multi-SFT, el idioma puede ir en el repo o en la ruta.
            if patron.search(a["path"]) or (fuente == "es" and patron.search(repo.split("/")[1])):
                yield repo, a


def bajar(repo, archivo):
    from newai.instalar import descargar

    destino = FASE4 / "fuente" / repo.replace("/", "_") / archivo["path"].replace("/", "_")
    descargar(f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(archivo['path'])}",
              destino, archivo["size"], (archivo.get("lfs") or {}).get("oid"))
    return destino


def filas_de(ruta):
    if ruta.suffix == ".parquet":
        import pyarrow.parquet as pq
        for lote in pq.ParquetFile(ruta).iter_batches(batch_size=500):
            yield from lote.to_pylist()
    else:
        import gzip
        abrir = gzip.open if ruta.suffix == ".gz" else open
        with abrir(ruta, "rt", encoding="utf-8") as f:
            texto = f.read() if ruta.suffix == ".json" else None
            if texto is not None:
                datos = json.loads(texto)
                yield from (datos if isinstance(datos, list) else datos.get("data", []))
            else:
                for linea in f:
                    if linea.strip():
                        yield json.loads(linea)


ROL = {"user": "user", "human": "user", "usuario": "user", "assistant": "assistant", "gpt": "assistant",
       "bot": "assistant", "model": "assistant", "system": "system", "sistema": "system"}


def mensajes(fila):
    """Entiende los formatos habituales y devuelve [{'rol', 'texto'}] o None."""
    for clave in ("messages", "conversations", "conversation", "chat"):
        lista = fila.get(clave)
        if isinstance(lista, list) and lista and isinstance(lista[0], dict):
            salida = []
            for m in lista:
                rol = ROL.get(str(m.get("role", m.get("from", ""))).lower())
                texto = m.get("content", m.get("value"))
                if rol is None or not isinstance(texto, str):
                    return None
                salida.append({"rol": rol, "texto": texto})
            return salida
    for p, r in (("instruction", "output"), ("prompt", "response"), ("question", "answer"),
                 ("input", "output"), ("prompt", "completion")):
        if isinstance(fila.get(p), str) and isinstance(fila.get(r), str):
            pregunta = fila[p]
            if p == "instruction" and fila.get("input"):
                pregunta += "\n\n" + fila["input"]
            return [{"rol": "user", "texto": pregunta}, {"rol": "assistant", "texto": fila[r]}]
    return None


def valida(ms):
    if not ms or not any(m["rol"] == "assistant" for m in ms) or ms[-1]["rol"] != "assistant":
        return False
    return not any(m["rol"] == "assistant" and (not m["texto"].strip() or NEGATIVAS.search(m["texto"])) for m in ms)


class Empaquetador:
    """Va metiendo conversaciones en filas de 1.025 tokens y las escribe a disco."""

    def __init__(self, nombre, relleno):
        self.ids = open(FASE4 / f"{nombre}_ids.bin", "wb")
        self.mascara = open(FASE4 / f"{nombre}_mascara.bin", "wb")
        self.relleno, self.fila, self.marca, self.filas = relleno, [], [], 0

    def meter(self, ids, mascara):
        if len(self.fila) + len(ids) > FILA:
            self.cerrar_fila()
        self.fila += ids
        self.marca += mascara

    def cerrar_fila(self):
        if not self.fila:
            return
        falta = FILA - len(self.fila)
        np.array(self.fila + [self.relleno] * falta, np.uint16).tofile(self.ids)
        np.array(self.marca + [0] * falta, np.uint8).tofile(self.mascara)
        self.fila, self.marca, self.filas = [], [], self.filas + 1

    def cerrar(self):
        self.cerrar_fila()
        self.ids.close()
        self.mascara.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explorar", action="store_true")
    a = ap.parse_args()
    if a.explorar:
        for fuente in FUENTES:
            print(f"== {fuente}: {', '.join(repos(fuente))}")
            for repo, archivo in elegidos(fuente):
                print(f"   {repo}/{archivo['path']}  {archivo['size'] / 1e6:.1f} MB")
        return

    FASE4.mkdir(parents=True, exist_ok=True)
    tok = tokenizador_chat()
    fin = tok.especiales[FIN]
    salida = {"entrena": Empaquetador("entrena", fin), "valida": Empaquetador("valida", fin)}
    resumen = {}
    for fuente, f in FUENTES.items():
        cuenta = {"leidas": 0, "formato": 0, "negativas": 0, "largas": 0, "usadas": 0, "tokens": 0}
        for repo, archivo in elegidos(fuente):
            if cuenta["tokens"] >= f["tokens"]:
                break
            ruta = bajar(repo, archivo)
            for fila in filas_de(ruta):
                cuenta["leidas"] += 1
                ms = mensajes(fila)
                if ms is None:
                    cuenta["formato"] += 1
                    continue
                if not valida(ms):
                    cuenta["negativas"] += 1
                    continue
                ids, mascara = conversacion(tok, ms)
                if len(ids) > FILA:
                    cuenta["largas"] += 1
                    continue
                destino = "valida" if zlib.crc32(json.dumps(ms, ensure_ascii=False).encode()) % 100 == 0 else "entrena"
                salida[destino].meter(ids, mascara)
                cuenta["usadas"] += 1
                cuenta["tokens"] += len(ids)
                if cuenta["tokens"] >= f["tokens"]:
                    break
            print(f"{fuente}: {archivo['path']} -> {cuenta['usadas']} conversaciones, "
                  f"{cuenta['tokens'] / 1e6:.1f} M tokens", flush=True)
        resumen[fuente] = cuenta
    for e in salida.values():
        e.cerrar()
    resumen["filas"] = {k: e.filas for k, e in salida.items()}
    (FASE4 / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
