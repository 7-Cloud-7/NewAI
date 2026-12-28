# Fase 2: tokenizador y primer GPT

Necesita PyTorch con CUDA y pyarrow. Desde esta carpeta, en orden:

1. `py -3 -m unittest pruebas`: comprueba el tokenizador y el modelo.
2. `py -3 preparar.py`: descarga unos 450 millones de caracteres de español (FineWeb-2), entrena el tokenizador y convierte todo en tokens. Guarda el resultado en `..\datos\fase2`.
3. `py -3 entrenar.py`: entrena el GPT. Cada 250 pasos muestra la pérdida, una frase de ejemplo y guarda el modelo. `--seguir` continúa si se interrumpe.
4. `py -3 generar.py "Había una vez"`: pide al modelo que continúe un texto.

| Archivo | Qué es |
|---|---|
| `tokenizador.py` | BPE propio: texto a tokens y vuelta |
| `modelo.py` | El GPT: atención, RoPE, RMSNorm, SwiGLU |
| `preparar.py` | Descarga y tokeniza los textos |
| `entrenar.py` | El bucle de entrenamiento |
| `generar.py` | Escribir con el modelo |
