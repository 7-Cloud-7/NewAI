# Fase 4: enseñarle a conversar

El modelo de la fase 3 continúa textos. Aquí aprende a **responder**: ve miles de
conversaciones marcadas con `<|usuario|>` y `<|asistente|>` y aprende que, tras
`<|asistente|>`, toca contestar y luego escribir `<|fin|>`.

Pasos (desde esta carpeta):

1. `py -3 formato.py`: enseña cómo queda una conversación en tokens y qué parte cuenta para el error.
2. `py -3 preparar.py --explorar` y luego `py -3 preparar.py`: descarga y prepara las conversaciones
   (smol-smoltalk en inglés y Multi-SFT en español, sin ejemplos de negarse). Unos 30 minutos.
3. `py -3 entrenar.py`: ajuste fino desde `datos\fase3\modelo_fase3_final.pt` (no lo toca).
   Guarda en `datos\fase4\modelo.pt`. Unas 2-3 horas; admite `--horas` y Ctrl+C como la fase 3.
4. `py -3 examen.py`: 50 preguntas; responden el modelo de la fase 3 y el de la fase 4, y Qwen pone nota.
5. Para chatear con él: en `config.json` cambia `"motor_tipo": "qwen"` por `"propio"` y abre NewAI.bat.

Archivos: `formato.py` (plantilla de chat), `preparar.py`, `entrenar.py`, `examen.py`,
y `newai\motor_propio.py` (el motor del chat para nuestro modelo).
