"""Paso 3: el mismo motor, pero con matrices enteras en vez de números sueltos.

Valor funciona, pero una red de verdad tiene millones de números y Python es
lento con ellos uno a uno. Tensor guarda una matriz de NumPy y hace la misma
retropropagación con operaciones de matrices, que NumPy calcula en C.
PyTorch es exactamente esta idea, ejecutada en la gráfica.
"""
import numpy as np


def _ajustar(grad, forma):
    """Deshace la "difusión" (broadcasting).

    Si sumamos un sesgo de forma (10,) a una matriz de (64, 10), NumPy repite el
    sesgo 64 veces. Hacia atrás, el sesgo debe recibir la suma de esas 64 copias.
    """
    while grad.ndim > len(forma):
        grad = grad.sum(axis=0)
    for eje, n in enumerate(forma):
        if n == 1 and grad.shape[eje] != 1:
            grad = grad.sum(axis=eje, keepdims=True)
    return grad


class Tensor:
    def __init__(self, dato, padres=(), requiere_grad=False):
        self.dato = np.asarray(dato, dtype=np.float32)
        self.grad = None
        self.requiere_grad = requiere_grad or any(p.requiere_grad for p in padres)
        self._padres = padres
        self._atras = lambda: None

    @property
    def forma(self):
        return self.dato.shape

    def _acumular(self, g):
        if self.requiere_grad:
            self.grad = g if self.grad is None else self.grad + g

    def __add__(self, otro):
        otro = otro if isinstance(otro, Tensor) else Tensor(otro)
        salida = Tensor(self.dato + otro.dato, (self, otro))

        def atras():
            self._acumular(_ajustar(salida.grad, self.forma))
            otro._acumular(_ajustar(salida.grad, otro.forma))
        salida._atras = atras
        return salida

    def __mul__(self, otro):
        otro = otro if isinstance(otro, Tensor) else Tensor(otro)
        salida = Tensor(self.dato * otro.dato, (self, otro))

        def atras():
            self._acumular(_ajustar(salida.grad * otro.dato, self.forma))
            otro._acumular(_ajustar(salida.grad * self.dato, otro.forma))
        salida._atras = atras
        return salida

    def __matmul__(self, otro):
        """Producto de matrices: el corazón de cualquier red. (n,k) @ (k,m) -> (n,m)."""
        salida = Tensor(self.dato @ otro.dato, (self, otro))

        def atras():
            # Si C = A @ B:  dA = dC @ Bᵀ   y   dB = Aᵀ @ dC
            self._acumular(salida.grad @ otro.dato.T)
            otro._acumular(self.dato.T @ salida.grad)
        salida._atras = atras
        return salida

    def relu(self):
        salida = Tensor(np.maximum(self.dato, 0), (self,))

        def atras():
            self._acumular(salida.grad * (self.dato > 0))
        salida._atras = atras
        return salida

    def entropia_cruzada(self, etiquetas):
        """Pérdida para clasificar. self son las puntuaciones (n, clases); etiquetas, la clase correcta.

        Softmax convierte puntuaciones en probabilidades; la pérdida es
        -log(probabilidad de la respuesta correcta), de media. Acertar con
        seguridad cuesta casi 0; fallar con seguridad cuesta mucho.
        """
        n = self.forma[0]
        z = self.dato - self.dato.max(axis=1, keepdims=True)  # restar el máximo evita desbordar exp()
        prob = np.exp(z)
        prob /= prob.sum(axis=1, keepdims=True)
        perdida = -np.log(prob[np.arange(n), etiquetas] + 1e-12).mean()
        salida = Tensor(perdida, (self,))

        def atras():
            # Resultado clásico: la derivada es (probabilidades - respuesta correcta) / n.
            g = prob.copy()
            g[np.arange(n), etiquetas] -= 1
            self._acumular(g / n * salida.grad)
        salida._atras = atras
        return salida

    def atras(self):
        orden, vistos, pila = [], set(), [(self, False)]
        while pila:
            nodo, hecho = pila.pop()
            if hecho:
                orden.append(nodo)
            elif id(nodo) not in vistos:
                vistos.add(id(nodo))
                pila.append((nodo, True))
                pila.extend((p, False) for p in nodo._padres)
        self.grad = np.ones_like(self.dato)
        for nodo in reversed(orden):
            if nodo.requiere_grad and nodo.grad is not None:
                nodo._atras()
