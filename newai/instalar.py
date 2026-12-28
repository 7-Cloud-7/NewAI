"""Descarga llama.cpp (GitHub) y el modelo (Hugging Face). Si se corta, continúa donde iba."""
import hashlib
import json
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from . import config

GITHUB = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
HF = "https://huggingface.co"
AGENTE = {"User-Agent": "llama-setup"}


def leer_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENTE), timeout=60) as r:
        return json.load(r)


def sha256(ruta):
    with open(ruta, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def descargar(url, destino, tamano, huella=None):
    """Descarga con reanudación y comprueba tamaño y huella antes de dar el archivo por bueno."""
    if destino.exists() and destino.stat().st_size == tamano:
        print(f"  Ya está: {destino.name}")
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")
    fallos = 0
    while (hecho := parcial.stat().st_size if parcial.exists() else 0) < tamano:
        cabeceras = dict(AGENTE, **({"Range": f"bytes={hecho}-"} if hecho else {}))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=cabeceras), timeout=60) as r:
                sigue = r.status == 206
                hecho = hecho if sigue else 0
                aviso = 0
                with open(parcial, "ab" if sigue else "wb") as f:
                    while bloque := r.read(1 << 20):
                        f.write(bloque)
                        hecho += len(bloque)
                        if time.time() - aviso > 5:
                            aviso = time.time()
                            print(f"  {destino.name}: {hecho / tamano:.0%} de {tamano / 1e9:.1f} GB", flush=True)
            fallos = 0
        except OSError as e:
            fallos += 1
            if fallos > 5:
                raise SystemExit(f"No se pudo descargar {destino.name}: {e}. Vuelve a ejecutarlo y continuará.")
            time.sleep(2 * fallos)
    if parcial.stat().st_size != tamano or (huella and sha256(parcial) != huella):
        parcial.unlink()
        raise SystemExit(f"{destino.name} llegó dañado y se ha borrado. Vuelve a ejecutarlo.")
    parcial.replace(destino)
    print(f"  Listo: {destino.name}")


def buscar_version():
    """La última versión estable. Desde la 1.x no trae los programas: nightly-tag.txt dice qué compilación los tiene."""
    version = leer_json(GITHUB + "/latest")
    puntero = next((a for a in version["assets"] if a["name"] == "nightly-tag.txt"), None)
    if puntero:
        with urllib.request.urlopen(urllib.request.Request(puntero["browser_download_url"], headers=AGENTE), timeout=60) as r:
            etiqueta = r.read(100).decode().strip()
        version = leer_json(f"{GITHUB}/tags/{urllib.parse.quote(etiqueta, safe='')}")
    return version


def instalar_motor():
    version = buscar_version()
    zips = [a for a in version["assets"] if a["name"].endswith("x64.zip") and "win-cuda" in a["name"]]
    programas = [a for a in zips if a["name"].startswith("llama-")]
    if not programas:
        raise SystemExit("La última versión de llama.cpp no trae el paquete de Windows con CUDA.")
    programa = sorted(programas, key=lambda a: a["name"])[0]  # la CUDA más antigua: exige menos al controlador
    cuda = programa["name"].split("win-cuda-")[1]
    necesarios = [programa] + [a for a in zips if a["name"].startswith("cudart") and a["name"].endswith(cuda)]
    print(f"Motor llama.cpp {version['tag_name']}")
    destino = config.MOTOR / version["tag_name"]
    for a in necesarios:
        paquete = config.MOTOR / a["name"]
        huella = (a.get("digest") or "").removeprefix("sha256:") or None
        descargar(a["browser_download_url"], paquete, a["size"], huella)
        with zipfile.ZipFile(paquete) as z:
            z.extractall(destino)


def instalar_modelo(ajustes):
    m = ajustes["modelo"]
    print(f"Modelo {m['repo']} ({m['carpeta']})")
    ruta = f"{HF}/api/models/{m['repo']}/tree/main/{urllib.parse.quote(m['carpeta'])}"
    archivos = [a for a in leer_json(ruta) if a["path"].endswith(".gguf")]
    if not archivos:
        raise SystemExit("No hay archivos del modelo en esa carpeta. Revisa config.json.")
    destino = config.MODELOS / m["carpeta"]
    falta = sum(a["size"] for a in archivos if not (destino / a["path"].split("/")[-1]).exists())
    config.MODELOS.mkdir(exist_ok=True)
    if shutil.disk_usage(config.MODELOS).free < falta + 5e9:
        raise SystemExit(f"Hacen falta {falta / 1e9 + 5:.0f} GB libres en este disco.")
    for a in archivos:
        url = f"{HF}/{m['repo']}/resolve/main/{urllib.parse.quote(a['path'])}"
        descargar(url, destino / a["path"].split("/")[-1], a["size"], (a.get("lfs") or {}).get("oid"))


def instalar(ajustes):
    instalar_motor()
    instalar_modelo(ajustes)
    print("Todo instalado. Arranca con: python -m newai")
