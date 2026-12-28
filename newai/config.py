"""Rutas y configuración. Todo lo que se puede cambiar está en config.json."""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
WEB = RAIZ / "web"
DATOS = RAIZ / "datos"      # conversaciones y registros
MOTOR = RAIZ / "motor"      # programa llama.cpp
MODELOS = RAIZ / "modelos"  # archivos del modelo


def cargar(ruta=RAIZ / "config.json"):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))
