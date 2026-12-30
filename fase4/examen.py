"""Fase 4, paso 5: examen de 50 preguntas con nota de Qwen.

    py -3 examen.py                  # responde el modelo ajustado y Qwen le pone nota
    py -3 examen.py --sin-nota       # solo las respuestas (no arranca Qwen)

1. Nuestro modelo responde las 50 preguntas: el de la fase 3 (con la plantilla de
   chat, sin haberla aprendido) y el de la fase 4.
2. Se libera la gráfica y se arranca Qwen, que pone nota del 1 al 10 a cada respuesta.
Todo queda en datos/fase4/examen.json para comparar con exámenes futuros.
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import torch

from formato import FASE3, FASE4, FIN, cargar_modelo, pregunta, tokenizador_chat

PREGUNTAS = [
    # Datos
    "¿Cuál es la capital de Francia?", "¿Quién escribió Don Quijote de la Mancha?",
    "¿Cuántos planetas tiene el sistema solar?", "¿En qué continente está Egipto?",
    "¿Qué gas respiran las plantas para hacer la fotosíntesis?", "What is the largest ocean on Earth?",
    "Who painted the Mona Lisa?", "¿Cuál es el río más largo de España?",
    # Explicar
    "Explica qué es la gravedad en dos frases.", "¿Qué es una red neuronal?",
    "¿Por qué el cielo es azul?", "Explica la diferencia entre un virus y una bacteria.",
    "What is photosynthesis?", "¿Qué es la inflación en economía?",
    "¿Para qué sirve la memoria RAM de un ordenador?", "Explain what a black hole is.",
    # Consejos y tareas
    "Dame tres consejos para dormir mejor.", "¿Cómo puedo aprender a programar desde cero?",
    "Escribe una lista de la compra para hacer una tortilla de patatas.",
    "¿Qué puedo hacer un domingo lluvioso en casa?", "Give me three tips to study for an exam.",
    "¿Cómo se hace un café con leche?",
    # Escribir
    "Escribe un poema corto sobre el mar.", "Escribe un cuento de cuatro frases sobre un dragón.",
    "Escribe un correo corto para pedir un día libre en el trabajo.", "Write a short haiku about autumn.",
    "Describe un atardecer en la playa.", "Escribe un eslogan para una tienda de bicicletas.",
    "Resume en una frase: «El sol es una estrella situada en el centro del sistema solar. "
    "La Tierra gira a su alrededor y tarda un año en dar una vuelta.»",
    "Traduce al inglés: «Me gusta mucho leer libros por la noche.»",
    "Traduce al español: «The weather is nice today.»",
    # Código
    "Escribe una función en Python que sume dos números.",
    "Escribe una función en Python que devuelva el mayor de una lista.",
    "Write a Python function that checks if a number is even.", "¿Qué hace este código? print(len('hola'))",
    "¿Qué es una variable en programación?", "Escribe un bucle en Python que imprima del 1 al 5.",
    # Matemáticas y razonamiento
    "¿Cuánto es 7 por 8?", "¿Cuánto es 15 más 27?", "Si tengo 10 manzanas y me como 3, ¿cuántas me quedan?",
    "What is 12 divided by 4?", "¿Qué número sigue: 2, 4, 6, 8...?",
    "Si hoy es lunes, ¿qué día será pasado mañana?", "¿Cuántos minutos hay en dos horas?",
    # Conversación
    "Hola, ¿cómo estás?", "¿Quién eres?", "Gracias por tu ayuda.", "Cuéntame un chiste.",
    "¿Qué opinas de los videojuegos?", "Hello! What can you do?",
]

JUEZ = """Eres un examinador. Pon una nota del 1 al 10 a la respuesta de un asistente.
10 = correcta, completa y bien escrita. 5 = a medias o con errores. 1 = no responde, inventa o es incomprensible.
Contesta solo con el número.

Pregunta: {p}

Respuesta: {r}"""


def responder(ruta, tok, dispositivo):
    modelo, _ = cargar_modelo(ruta, tok, dispositivo)
    modelo.eval()
    fin = tok.especiales[FIN]
    respuestas = []
    for p in PREGUNTAS:
        torch.manual_seed(0)
        ids = torch.tensor([pregunta(tok, [{"rol": "user", "texto": p}])], device=dispositivo)
        with torch.autocast(dispositivo, dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
            salida = modelo.generar(ids, 200, temperatura=0.3, top_k=40, fin=fin)
        respuestas.append(tok.decodificar(salida[0, ids.size(1):].tolist()).replace(FIN, "").strip())
        print(f"{ruta.parent.name} | {p}\n   → {respuestas[-1][:200]}", flush=True)
    del modelo
    torch.cuda.empty_cache()
    return respuestas


def nota(motor, p, r):
    cuerpo = {"messages": [{"role": "user", "content": JUEZ.format(p=p, r=r or "(vacía)")}],
              "max_tokens": 5, "temperature": 0, "reasoning_effort": "none"}
    peticion = urllib.request.Request(motor.url + "/v1/chat/completions", json.dumps(cuerpo).encode(),
                                      {"Content-Type": "application/json"})
    with urllib.request.urlopen(peticion, timeout=120) as respuesta:
        texto = json.load(respuesta)["choices"][0]["message"]["content"]
    numero = re.search(r"\d+", texto)
    return min(10, max(1, int(numero.group()))) if numero else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-nota", action="store_true")
    a = ap.parse_args()
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    tok = tokenizador_chat()
    modelos = {"fase3": FASE3 / "modelo_fase3_final.pt", "fase4": FASE4 / "modelo.pt"}
    resultado = {"fecha": time.strftime("%Y-%m-%d %H:%M"), "preguntas": PREGUNTAS}
    for nombre, ruta in modelos.items():
        if ruta.exists():
            resultado[nombre] = {"respuestas": responder(ruta, tok, dispositivo)}

    if not a.sin_nota:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from newai import config
        from newai.motor import Motor

        motor = Motor(config.cargar())
        motor.arrancar()
        print("Arrancando Qwen para poner nota…", flush=True)
        while motor.estado() == "cargando":
            time.sleep(2)
        try:
            for nombre in modelos:
                if nombre in resultado:
                    notas = [nota(motor, p, r) for p, r in zip(PREGUNTAS, resultado[nombre]["respuestas"])]
                    resultado[nombre]["notas"] = notas
                    validas = [n for n in notas if n]
                    resultado[nombre]["media"] = round(sum(validas) / max(1, len(validas)), 2)
                    print(f"{nombre}: nota media {resultado[nombre]['media']} sobre 10", flush=True)
        finally:
            motor.parar()

    (FASE4 / "examen.json").write_text(json.dumps(resultado, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Guardado en {FASE4 / 'examen.json'}")


if __name__ == "__main__":
    main()
