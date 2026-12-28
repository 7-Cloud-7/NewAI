# NewAI

Un modelo de lenguaje construido desde cero, pieza a pieza, para aprender cómo funciona por dentro, y un chat local para usarlo.

- **El modelo propio** (`fase1`, `fase2`, `fase3`): un motor de derivadas hecho a mano, un tokenizador BPE propio y un GPT (RoPE, RMSNorm, SwiGLU) entrenado en una RTX 3060 con textos públicos en español, inglés y código. PyTorch solo se usa para calcular en la gráfica y derivar.
- **El chat** (`newai`, `web`): una aplicación local, sin librerías externas, que hoy funciona con Qwen mediante llama.cpp de forma provisional y más adelante usará el modelo propio.

| Carpeta | Qué hay |
|---|---|
| `fase1` | Motor de derivadas (`valor.py`, `tensor.py`) y una red que reconoce dígitos (MNIST, 96 %) |
| `fase2` | Tokenizador BPE de 8.192 tokens y un GPT de 13,8 millones de parámetros |
| `fase3` | Tokenizador de 32.768 tokens y un GPT de 124 millones, entrenado por sesiones con 2.500 millones de tokens |
| `newai`, `web` | El chat local |
| `tests` | Pruebas del chat |

Cada carpeta de fase tiene un `LEEME.md` con los pasos. Los datos, los modelos entrenados y los pesos de Qwen no están en el repositorio: se descargan o se generan con los programas (carpeta `datos/`).

## El chat

Solo necesita Python 3.11 o posterior, sin instalar librerías.

1. `py -3 -m newai instalar` descarga el motor y el modelo (unos 35 GB, una sola vez). Si se corta, repítelo y continúa.
2. Haz doble clic en `NewAI.bat`. Se abre el chat en el navegador.
3. `py -3 -m newai medir` mide la velocidad en tu equipo.

Todo se queda en este ordenador: el chat solo escucha en `127.0.0.1` y las conversaciones están en `datos/chats.db`.

### Cómo funciona

| Archivo | Qué hace |
|---|---|
| `newai/motor.py` | Arranca llama.cpp, le manda la conversación y recibe la respuesta trozo a trozo |
| `newai/historial.py` | Guarda las conversaciones |
| `newai/servidor.py` | Une la interfaz, el historial y el motor |
| `newai/instalar.py` | Descarga y comprueba el motor y el modelo |
| `web/` | La interfaz del chat |

El modelo no recuerda nada por sí solo. En cada mensaje, `motor.py` le vuelve a enviar toda la conversación, y si no cabe quita lo más antiguo.

### Cambiar cosas (`config.json`)

- `instrucciones`: la personalidad. El modelo la lee antes de cada conversación.
- `modelo`: repositorio de Hugging Face y carpeta. Cámbialo y repite `instalar` para usar otro modelo.
- `motor.contexto`: cuánta conversación recuerda, en tokens.
- `motor.opciones`: opciones de llama.cpp. Si falta memoria en la gráfica, sube el número de `--n-cpu-moe` (hasta 40).

## Pruebas

- Chat: `py -3 -m unittest discover tests`
- Fases: `py -3 pruebas.py` dentro de `fase1` o `fase2`

## Licencia

MIT. Ver `LICENSE`.
