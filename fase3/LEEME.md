# Fase 3: preentrenar el modelo de 124M

Necesita lo mismo que la fase 2 (PyTorch con CUDA, pyarrow y triton-windows). Desde esta carpeta:

1. `py -3 velocidad.py`: mide tokens por segundo en tu gráfica (opcional).
2. `py -3 preparar.py`: descarga los textos (español, inglés y código), entrena el
   tokenizador de 32.768 tokens y lo convierte todo en tokens en `datos\fase3`. Tarda
   horas, sobre todo por la descarga. Se puede cortar y volver a lanzar: sigue donde iba.
3. `py -3 entrenar.py --horas 8`: entrena 8 horas y guarda. Repetir hasta terminar.
   Ctrl+C también para y guarda. Cierra los juegos mientras entrena.

4. `py -3 generar.py`: prueba el modelo guardado (aunque no haya terminado). Escribe el principio
   de un texto y lo continúa. Todavía no conversa.

Archivos en `datos\fase3`: `tokenizador.json`, `es_/en_/codigo_entrena.bin` y `_valida.bin`,
`progreso_*.json` (por dónde va la preparación), `modelo.pt` y `registro.csv`.
