"""El motor con el modelo propio de NewAI (fase 4), en vez de Qwen.

Tiene la misma forma que Motor (arrancar, parar, estado, responder), así que
la página del chat funciona igual con uno u otro. Se elige en config.json:
"motor_tipo": "propio" (o "qwen", el de siempre).
"""
import sys
import threading
import time

from . import config
from .motor import ErrorMotor

FASE4 = config.RAIZ / "fase4"


class MotorPropio:
    def __init__(self, ajustes):
        self.ajustes = ajustes["propio"]
        self.modelo = self.tok = None
        self.fallo = None
        self.hilo = None
        self.cerrojo = threading.Lock()  # una respuesta cada vez: la gráfica es una

    def arrancar(self):
        if self.hilo is None:
            self.hilo = threading.Thread(target=self._cargar, daemon=True)
            self.hilo.start()

    def _cargar(self):
        try:
            sys.path.insert(0, str(FASE4))
            import torch
            from formato import cargar_modelo, tokenizador_chat

            self.torch = torch
            self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
            self.tok = tokenizador_chat()
            ruta = config.RAIZ / self.ajustes["modelo"]
            self.modelo, _ = cargar_modelo(ruta, self.tok, self.dispositivo)
            self.modelo.eval()
        except Exception as e:  # se enseña en la página como error del motor
            self.fallo = f"No se pudo cargar el modelo propio: {e}"

    def parar(self):
        self.modelo = None

    def estado(self):
        if self.fallo:
            return "error"
        if self.hilo is None:
            return "apagado"
        return "listo" if self.modelo is not None else "cargando"

    def responder(self, mensajes, pensar=False):
        """Escribe la respuesta token a token: ('texto', str) y al final ('datos', dict)."""
        if self.estado() != "listo":
            raise ErrorMotor(self.fallo or "El modelo propio todavía se está cargando.")
        from formato import FIN, pregunta

        torch, tok, a = self.torch, self.tok, self.ajustes
        contexto = self.modelo.config.contexto
        maximo = min(a["max_tokens"], contexto // 2)
        # Se quitan los mensajes más antiguos hasta que la pregunta y la respuesta quepan.
        ms = [{"rol": m["rol"], "texto": m["texto"]} for m in mensajes]
        ids = pregunta(tok, ms)
        while len(ids) + maximo > contexto and len(ms) > 1:
            ms = ms[2:] if len(ms) > 2 else ms[1:]
            ids = pregunta(tok, ms)
        ids = ids[-(contexto - maximo):]
        fin = tok.especiales[FIN]
        x = torch.tensor([ids], device=self.dispositivo)
        nuevos, enviado, inicio = [], "", time.time()
        with self.cerrojo, torch.no_grad(), torch.autocast(self.dispositivo, dtype=torch.bfloat16,
                                                           enabled=self.dispositivo == "cuda"):
            for _ in range(maximo):
                puntuaciones, _ = self.modelo(x[:, -contexto:])
                p = puntuaciones[:, -1, :].float()
                for t in set(nuevos[-64:]):  # castigo a repetir: frena los bucles
                    p[0, t] = p[0, t] / a["castigo"] if p[0, t] > 0 else p[0, t] * a["castigo"]
                p = p / max(a["temperatura"], 1e-5)
                corte = torch.topk(p, a["top_k"]).values[:, [-1]]
                p[p < corte] = -float("inf")
                siguiente = torch.multinomial(torch.softmax(p, -1), 1)
                t = siguiente.item()
                if t == fin:
                    break
                nuevos.append(t)
                x = torch.cat((x, siguiente), 1)
                texto = tok.decodificar(nuevos)
                if not texto.endswith("\ufffd"):  # no partir una letra de varios bytes
                    yield "texto", texto[len(enviado):]
                    enviado = texto
        datos = {"tokens_s": round(len(nuevos) / max(time.time() - inicio, 1e-3), 1)}
        if len(nuevos) == maximo:
            datos["cortada"] = True
        yield "datos", datos
