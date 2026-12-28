"""El tokenizador de la fase 3: el mismo BPE de la fase 2, preparado para 32.768 tokens.

Cambio respecto a la fase 2: al entrenar, buscar la pareja más repetida ya no
recorre todas las parejas en cada fusión (con 32.768 tokens y textos en tres
idiomas serían horas), sino que las guarda en un montón (heap), una estructura
que siempre tiene la mayor arriba. El resultado es exactamente el mismo.


Un modelo no lee letras: lee números enteros, llamados tokens. Hay tres opciones:
  - Una letra por token: vocabulario pequeño, pero los textos salen larguísimos.
  - Una palabra por token: textos cortos, pero millones de palabras posibles y
    ninguna forma de escribir una palabra nueva.
  - BPE (Byte Pair Encoding), lo que usan GPT, Claude y Qwen: se empieza con los
    256 bytes posibles y se fusiona, una y otra vez, la pareja de tokens que más
    se repite. Las palabras frecuentes acaban siendo un token ("que", " de") y
    las raras se escriben con trozos ("des" + "ox" + "irr" + "ibon" + "ucleico").
    Como la base son bytes, puede escribir cualquier texto, emojis incluidos.
"""
import heapq
import json
import re
from collections import Counter, defaultdict

# Antes de fusionar, el texto se corta en trozos para que un token nunca mezcle
# una palabra con la puntuación o con la siguiente palabra. El espacio va pegado
# al principio de la palabra: " casa" y "casa" son tokens distintos.
TROCEO = re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+(?!\S)|\s+")
FIN = "<|fin|>"  # separa documentos: le enseña al modelo dónde acaba un texto


class Tokenizador:
    def __init__(self, fusiones=(), especiales=(FIN,)):
        # fusiones[i] = (a, b): la pareja que se convirtió en el token 256 + i
        self.fusiones = [tuple(f) for f in fusiones]
        self.rango = {par: i for i, par in enumerate(self.fusiones)}
        self.bytes_de = [bytes([i]) for i in range(256)]
        for a, b in self.fusiones:
            self.bytes_de.append(self.bytes_de[a] + self.bytes_de[b])
        self.especiales = {s: len(self.bytes_de) + i for i, s in enumerate(especiales)}
        self.de_especial = {i: s for s, i in self.especiales.items()}
        self._cache = {}

    @property
    def tamano(self):
        return len(self.bytes_de) + len(self.especiales)

    # --- Entrenamiento ----------------------------------------------------

    @classmethod
    def entrenar(cls, texto, tamano=8192, especiales=(FIN,), avisar=print):
        """Aprende las fusiones a partir de un texto de ejemplo."""
        frecuencia = Counter(TROCEO.findall(texto))
        palabras = [list(t.encode("utf-8")) for t in frecuencia]
        veces = list(frecuencia.values())

        # Cuántas veces aparece cada pareja, y en qué palabras. Al fusionar solo
        # se recalculan las palabras afectadas, no todo el texto: es lo que hace
        # que entrenar tarde segundos en vez de horas.
        cuenta = defaultdict(int)
        donde = defaultdict(set)
        for i, p in enumerate(palabras):
            for par in zip(p, p[1:]):
                cuenta[par] += veces[i]
                donde[par].add(i)

        fusiones = []
        objetivo = tamano - 256 - len(especiales)
        # El montón guarda (-veces, pareja). Cuando una cuenta cambia no se
        # borra la entrada vieja: al sacarla se compara con la cuenta real y,
        # si no coincide, se descarta. En caso de empate gana la pareja menor,
        # igual en cualquier ordenador.
        monton = [(-n, par) for par, n in cuenta.items()]
        heapq.heapify(monton)
        while len(fusiones) < objetivo and monton:
            n, mejor = heapq.heappop(monton)
            if cuenta.get(mejor, 0) != -n:
                continue
            if -n < 2:
                break
            nuevo = 256 + len(fusiones)
            fusiones.append(mejor)
            tocadas = set()
            for i in list(donde[mejor]):
                p = palabras[i]
                for par in zip(p, p[1:]):  # quitar las parejas viejas de esta palabra
                    cuenta[par] -= veces[i]
                    if cuenta[par] <= 0:
                        del cuenta[par]
                    donde[par].discard(i)
                    tocadas.add(par)
                palabras[i] = p = _fusionar(p, mejor, nuevo)
                for par in zip(p, p[1:]):  # y contar las nuevas
                    cuenta[par] += veces[i]
                    donde[par].add(i)
                    tocadas.add(par)
            donde.pop(mejor, None)
            cuenta.pop(mejor, None)
            for par in tocadas:
                if par in cuenta:
                    heapq.heappush(monton, (-cuenta[par], par))
            if avisar and len(fusiones) % 2000 == 0:
                avisar(f"  {len(fusiones)} fusiones de {objetivo}")
        return cls(fusiones, especiales)

    # --- Uso ----------------------------------------------------------------

    def _trozo(self, texto):
        if texto in self._cache:
            return self._cache[texto]
        ids = list(texto.encode("utf-8"))
        while len(ids) > 1:
            # Aplicar primero la fusión más antigua posible, como al entrenar.
            par = min(zip(ids, ids[1:]), key=lambda p: self.rango.get(p, 1 << 30))
            if par not in self.rango:
                break
            ids = _fusionar(ids, par, 256 + self.rango[par])
        if len(self._cache) < 2_000_000:
            self._cache[texto] = ids
        return ids

    def codificar(self, texto):
        """Texto -> lista de tokens. Los especiales escritos tal cual se respetan."""
        salida = []
        partes = re.split("(" + "|".join(map(re.escape, self.especiales)) + ")", texto) if self.especiales else [texto]
        for parte in partes:
            if parte in self.especiales:
                salida.append(self.especiales[parte])
            else:
                for t in TROCEO.findall(parte):
                    salida.extend(self._trozo(t))
        return salida

    def decodificar(self, ids):
        trozos = []
        for i in ids:
            trozos.append(self.de_especial[i].encode() if i in self.de_especial else self.bytes_de[i])
        return b"".join(trozos).decode("utf-8", errors="replace")

    def ver(self, texto):
        """Muestra cómo se trocea un texto. Útil para entender qué ve el modelo."""
        return [self.decodificar([i]) for i in self.codificar(texto)]

    def guardar(self, ruta):
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump({"fusiones": self.fusiones, "especiales": list(self.especiales)}, f)

    @classmethod
    def cargar(cls, ruta):
        with open(ruta, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["fusiones"], d["especiales"])


def _fusionar(ids, par, nuevo):
    salida, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == par[0] and ids[i + 1] == par[1]:
            salida.append(nuevo)
            i += 2
        else:
            salida.append(ids[i])
            i += 1
    return salida
