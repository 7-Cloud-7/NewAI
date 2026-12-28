"""Ejemplo 2: una red que reconoce dígitos escritos a mano (MNIST), con nuestro Tensor.

MNIST son 70.000 imágenes de 28x28 píxeles de dígitos del 0 al 9.
La red ve 784 números (los píxeles) y devuelve 10 puntuaciones, una por dígito.

    python digitos.py
"""
import gzip
import os
import time
import urllib.request
from pathlib import Path

# Con matrices pequeñas, repartir cada cálculo entre muchos hilos cuesta más que
# hacerlo: en un Ryzen de 16 hilos, 4 hilos van unas 40 veces más rápido que el
# valor por defecto. Tiene que fijarse antes de importar NumPy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np  # noqa: E402

from tensor import Tensor  # noqa: E402

URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
CARPETA = Path(__file__).resolve().parent.parent / "datos" / "mnist"


def cargar(nombre):
    ruta = CARPETA / nombre
    if not ruta.exists():
        CARPETA.mkdir(parents=True, exist_ok=True)
        print(f"Descargando {nombre}…")
        urllib.request.urlretrieve(URL + nombre, ruta)
    with gzip.open(ruta) as f:
        datos = np.frombuffer(f.read(), np.uint8)
    # Formato IDX: 16 bytes de cabecera en imágenes y 8 en etiquetas.
    return datos[16:].reshape(-1, 784) / 255.0 if "images" in nombre else datos[8:]


def capa(entradas, salidas, rng):
    # Inicialización de He: pesos al azar con la escala justa para que la señal
    # no se apague ni se dispare al atravesar capas con relu.
    w = Tensor(rng.normal(0, np.sqrt(2 / entradas), (entradas, salidas)), requiere_grad=True)
    b = Tensor(np.zeros(salidas), requiere_grad=True)
    return w, b


def main():
    x_ent, y_ent = cargar("train-images-idx3-ubyte.gz"), cargar("train-labels-idx1-ubyte.gz")
    x_test, y_test = cargar("t10k-images-idx3-ubyte.gz"), cargar("t10k-labels-idx1-ubyte.gz")
    rng = np.random.default_rng(0)
    (w1, b1), (w2, b2) = capa(784, 128, rng), capa(128, 10, rng)
    parametros = [w1, b1, w2, b2]
    print(f"Red de 784 → 128 → 10: {sum(p.dato.size for p in parametros):,} parámetros".replace(",", "."))

    def red(x):
        return (Tensor(x) @ w1 + b1).relu() @ w2 + b2

    def precision(x, y):
        return (red(x).dato.argmax(axis=1) == y).mean()

    print(f"Antes de entrenar acierta el {precision(x_test, y_test):.1%} (al azar sería 10%)")
    lote, ritmo = 64, 0.1
    for epoca in range(1, 4):
        inicio = time.time()
        orden = rng.permutation(len(x_ent))
        for i in range(0, len(orden), lote):
            # Descenso del gradiente estocástico: cada paso usa solo 64 imágenes.
            # Es menos exacto que usar las 60.000, pero miles de veces más rápido.
            idx = orden[i:i + lote]
            perdida = red(x_ent[idx]).entropia_cruzada(y_ent[idx])
            for p in parametros:
                p.grad = None
            perdida.atras()
            for p in parametros:
                p.dato -= ritmo * p.grad
        print(f"época {epoca}: acierta el {precision(x_test, y_test):.1%} de imágenes que nunca ha visto "
              f"({time.time() - inicio:.0f} s)")


if __name__ == "__main__":
    main()
