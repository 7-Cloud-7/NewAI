"""Fase 4, paso 1: la plantilla de chat.

Una conversación se convierte en tokens así:

    <|sistema|>Eres NewAI...<|fin|>
    <|usuario|>¿Capital de Francia?<|fin|>
    <|asistente|>París.<|fin|>

Y junto a cada token va una marca (máscara): 1 si es parte de una respuesta del
asistente (lo que el modelo debe aprender a escribir), 0 si no. El error solo se
mide donde hay un 1.

Las tres fichas nuevas se añaden al final del tokenizador de la fase 3, así que
todos los tokens que ya existían conservan su número (<|fin|> incluido).
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fase3"))
from modelo import GPT, Config  # noqa: E402
from tokenizador import FIN, Tokenizador  # noqa: E402

SISTEMA, USUARIO, ASISTENTE = "<|sistema|>", "<|usuario|>", "<|asistente|>"
ROLES = {"system": SISTEMA, "user": USUARIO, "assistant": ASISTENTE}
RAIZ = Path(__file__).resolve().parent.parent
FASE3 = RAIZ / "datos" / "fase3"
FASE4 = RAIZ / "datos" / "fase4"
INSTRUCCIONES = "Eres NewAI, un asistente. Responde de forma directa, clara y completa, en el idioma en que te hablen."


def tokenizador_chat():
    """El tokenizador de la fase 3 con las tres fichas de chat añadidas."""
    base = Tokenizador.cargar(FASE3 / "tokenizador.json")
    especiales = list(base.especiales) + [s for s in (SISTEMA, USUARIO, ASISTENTE) if s not in base.especiales]
    return Tokenizador(base.fusiones, especiales)


def conversacion(tok, mensajes, sistema=INSTRUCCIONES):
    """[{'rol': 'user'|'assistant'|'system', 'texto': ...}] -> (tokens, máscara)."""
    ids, mascara = [], []
    if sistema and not any(m["rol"] == "system" for m in mensajes):
        mensajes = [{"rol": "system", "texto": sistema}, *mensajes]
    for m in mensajes:
        cuerpo = tok.codificar(m["texto"].strip()) + [tok.especiales[FIN]]
        aprende = 1 if m["rol"] == "assistant" else 0
        ids += [tok.especiales[ROLES[m["rol"]]]] + cuerpo
        mascara += [0] + [aprende] * len(cuerpo)
    return ids, mascara


def pregunta(tok, mensajes, sistema=INSTRUCCIONES):
    """Lo que se le da al modelo para que responda: la conversación + <|asistente|>."""
    ids, _ = conversacion(tok, mensajes, sistema)
    return ids + [tok.especiales[ASISTENTE]]


def ampliar(modelo, vocabulario):
    """Añade filas a la tabla de tokens para las fichas nuevas.

    Cada fila nueva empieza siendo la media de todas las demás: un punto de
    partida neutro que el ajuste fino moverá a su sitio.
    """
    viejo = modelo.incrustacion.weight.data
    if vocabulario == viejo.size(0):
        return modelo
    nuevo = torch.nn.Embedding(vocabulario, viejo.size(1)).to(viejo.device, viejo.dtype)
    nuevo.weight.data[: viejo.size(0)] = viejo
    nuevo.weight.data[viejo.size(0):] = viejo.mean(0)
    modelo.incrustacion = nuevo
    modelo.cabeza = torch.nn.Linear(viejo.size(1), vocabulario, bias=False).to(viejo.device, viejo.dtype)
    modelo.cabeza.weight = modelo.incrustacion.weight  # entrada y salida siguen compartiendo matriz
    modelo.config.vocabulario = vocabulario
    return modelo


def cargar_modelo(ruta, tok, dispositivo="cuda"):
    """Carga un modelo de la fase 3 o 4 y lo deja con el tamaño de tabla del tokenizador de chat."""
    guardado = torch.load(ruta, map_location="cpu")
    modelo = GPT(Config(**guardado["config"]))
    modelo.load_state_dict(guardado["modelo"])
    return ampliar(modelo, tok.tamano).to(dispositivo), guardado


if __name__ == "__main__":
    tok = tokenizador_chat()
    ids, mascara = conversacion(tok, [{"rol": "user", "texto": "¿Capital de Francia?"},
                                      {"rol": "assistant", "texto": "París."}])
    print(f"Vocabulario: {tok.tamano} tokens ({', '.join(tok.especiales)})\n")
    for i, m in zip(ids, mascara):
        print(f"{'cuenta' if m else '  -   '}  {i:6d}  {tok.decodificar([i])!r}")
