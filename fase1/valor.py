"""Paso 1: un motor de derivadas para números sueltos.

Una red neuronal aprende así:
  1. Hace una predicción con sus parámetros (pesos).
  2. Mide cuánto se equivoca con un número: la pérdida.
  3. Calcula, para cada peso, cómo cambia la pérdida si ese peso sube un poco:
     su derivada o gradiente.
  4. Mueve cada peso un poco en la dirección que baja la pérdida y repite.

El paso 3 es el difícil. La clase Valor lo resuelve: cada número recuerda de qué
operación salió, y al final recorremos esas operaciones hacia atrás aplicando la
regla de la cadena. Eso es la retropropagación (backpropagation).
"""
import math


class Valor:
    def __init__(self, dato, padres=(), operacion=""):
        self.dato = float(dato)
        self.grad = 0.0              # d(pérdida) / d(este valor), se llena en atras()
        self._padres = padres        # los Valor de los que salió este
        self._operacion = operacion  # solo para depurar: "+", "*", "tanh"…
        self._atras = lambda: None   # cómo repartir mi gradiente entre mis padres

    def __repr__(self):
        return f"Valor(dato={self.dato:.4f}, grad={self.grad:.4f})"

    # --- Operaciones -----------------------------------------------------
    # Cada una calcula su resultado (hacia delante) y guarda la regla para
    # devolver el gradiente a sus entradas (hacia atrás).

    def __add__(self, otro):
        otro = otro if isinstance(otro, Valor) else Valor(otro)
        salida = Valor(self.dato + otro.dato, (self, otro), "+")

        def atras():
            # Si c = a + b, subir a en 1 sube c en 1: dc/da = 1 y dc/db = 1.
            self.grad += salida.grad
            otro.grad += salida.grad
        salida._atras = atras
        return salida

    def __mul__(self, otro):
        otro = otro if isinstance(otro, Valor) else Valor(otro)
        salida = Valor(self.dato * otro.dato, (self, otro), "*")

        def atras():
            # Si c = a * b: dc/da = b y dc/db = a.
            self.grad += otro.dato * salida.grad
            otro.grad += self.dato * salida.grad
        salida._atras = atras
        return salida

    def __pow__(self, n):
        assert isinstance(n, (int, float)), "solo potencias con un número fijo"
        salida = Valor(self.dato ** n, (self,), f"**{n}")

        def atras():
            # d(a^n)/da = n * a^(n-1)
            self.grad += n * self.dato ** (n - 1) * salida.grad
        salida._atras = atras
        return salida

    def tanh(self):
        t = math.tanh(self.dato)
        salida = Valor(t, (self,), "tanh")

        def atras():
            # d(tanh a)/da = 1 - tanh(a)^2
            self.grad += (1 - t * t) * salida.grad
        salida._atras = atras
        return salida

    def relu(self):
        salida = Valor(max(0.0, self.dato), (self,), "relu")

        def atras():
            # relu deja pasar lo positivo y corta lo negativo; su derivada es 1 o 0.
            self.grad += (self.dato > 0) * salida.grad
        salida._atras = atras
        return salida

    def exp(self):
        e = math.exp(self.dato)
        salida = Valor(e, (self,), "exp")

        def atras():
            self.grad += e * salida.grad  # la derivada de e^a es e^a
        salida._atras = atras
        return salida

    def log(self):
        salida = Valor(math.log(self.dato), (self,), "log")

        def atras():
            self.grad += salida.grad / self.dato  # d(ln a)/da = 1/a
        salida._atras = atras
        return salida

    # Las demás operaciones se construyen con las anteriores.
    def __neg__(self): return self * -1
    def __sub__(self, otro): return self + (-otro)
    def __truediv__(self, otro): return self * otro ** -1
    def __radd__(self, otro): return self + otro
    def __rmul__(self, otro): return self * otro
    def __rsub__(self, otro): return Valor(otro) - self
    def __rtruediv__(self, otro): return Valor(otro) / self

    # --- Retropropagación ------------------------------------------------

    def atras(self):
        """Calcula el gradiente de este valor respecto a todos los que lo produjeron."""
        # Orden topológico: cada nodo aparece después de todos sus padres.
        # Así, al recorrerlo al revés, un nodo ya ha recibido todo su gradiente
        # antes de repartirlo a sus padres.
        orden, vistos = [], set()
        pila = [(self, False)]
        while pila:  # sin recursión, para no chocar con el límite de Python
            nodo, hecho = pila.pop()
            if hecho:
                orden.append(nodo)
            elif id(nodo) not in vistos:
                vistos.add(id(nodo))
                pila.append((nodo, True))
                pila.extend((p, False) for p in nodo._padres)
        self.grad = 1.0  # d(pérdida)/d(pérdida) = 1
        for nodo in reversed(orden):
            nodo._atras()
