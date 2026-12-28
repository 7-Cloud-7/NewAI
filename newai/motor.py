"""Arranca llama.cpp y habla con él. Aquí se convierte una conversación en texto nuevo."""
import json
import subprocess
import sys
import urllib.error
import urllib.request

from . import config


class ErrorMotor(Exception):
    pass


class Motor:
    def __init__(self, ajustes, url=None):
        self.ajustes = ajustes
        self.url = url or f"http://127.0.0.1:{ajustes['motor']['puerto']}"
        self.proceso = None

    # --- Arranque -------------------------------------------------------

    def orden(self):
        """La línea de comandos completa con la que se arranca llama.cpp."""
        nombre = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        programa = next(iter(sorted(config.MOTOR.rglob(nombre))), None)
        carpeta = config.MODELOS / self.ajustes["modelo"]["carpeta"]
        # Un modelo partido en trozos se abre por el primero; llama.cpp encuentra el resto.
        modelo = next(iter(sorted(carpeta.glob("*.gguf"))), None)
        if not programa or not modelo:
            raise ErrorMotor("Falta el motor o el modelo. Ejecuta primero: python -m newai instalar")
        m = self.ajustes["motor"]
        return [str(programa), "-m", str(modelo), "--host", "127.0.0.1", "--port", str(m["puerto"]),
                "--ctx-size", str(m["contexto"]), *m["opciones"]]

    def arrancar(self):
        if self.estado() != "apagado":
            return  # ya hay uno en marcha: se aprovecha
        orden = self.orden()
        config.DATOS.mkdir(exist_ok=True)
        with open(config.DATOS / "motor.log", "w", encoding="utf-8") as registro:
            self.proceso = subprocess.Popen(orden, stdout=registro, stderr=subprocess.STDOUT)

    def parar(self):
        if self.proceso and self.proceso.poll() is None:
            self.proceso.terminate()
            try:
                self.proceso.wait(10)
            except subprocess.TimeoutExpired:
                self.proceso.kill()

    def estado(self):
        """'listo', 'cargando', 'apagado' o 'error' (se cerró solo)."""
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2):
                return "listo"
        except urllib.error.HTTPError:
            return "cargando"
        except OSError:
            if self.proceso is None:
                return "apagado"
            return "cargando" if self.proceso.poll() is None else "error"

    # --- Conversación ---------------------------------------------------

    def preparar(self, mensajes):
        """Añade las instrucciones y quita lo más antiguo si no cabe en el contexto."""
        instrucciones = self.ajustes["instrucciones"]
        # Estimación prudente: unos 3 caracteres por token en español.
        libre = (self.ajustes["motor"]["contexto"] - self.ajustes["respuesta"]["max_tokens"]) * 3 - len(instrucciones)
        elegidos = []
        for m in reversed(mensajes):
            libre -= len(m["texto"]) + 20
            if libre < 0 and elegidos:
                break
            elegidos.append({"role": m["rol"], "content": m["texto"]})
        elegidos.reverse()
        while len(elegidos) > 1 and elegidos[0]["role"] != "user":
            elegidos.pop(0)
        return [{"role": "system", "content": instrucciones}, *elegidos]

    def responder(self, mensajes, pensar=False):
        """Genera la respuesta trozo a trozo: ('pensamiento'|'texto', str) y al final ('datos', dict)."""
        r = self.ajustes["respuesta"]
        cuerpo = {
            "messages": self.preparar(mensajes), "stream": True, "max_tokens": r["max_tokens"],
            "reasoning_effort": "high" if pensar else "none", **r["pensar" if pensar else "rapido"],
        }
        peticion = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(cuerpo).encode(),
                                          {"Content-Type": "application/json"})
        try:
            respuesta = urllib.request.urlopen(peticion, timeout=600)
        except urllib.error.HTTPError as e:
            raise ErrorMotor(f"El motor rechazó la petición: {e.read().decode(errors='replace')[:500]}") from e
        except OSError as e:
            raise ErrorMotor("El motor no responde. Mira datos/motor.log.") from e
        datos = {}
        with respuesta:
            for linea in respuesta:
                linea = linea.decode("utf-8").strip()
                if not linea.startswith("data:"):
                    continue
                contenido = linea[5:].strip()
                if contenido == "[DONE]":
                    break
                trozo = json.loads(contenido)
                if "error" in trozo:
                    raise ErrorMotor(str(trozo["error"]))
                if "timings" in trozo:
                    datos["tokens_s"] = round(trozo["timings"].get("predicted_per_second", 0), 1)
                for opcion in trozo.get("choices", []):
                    delta = opcion.get("delta", {})
                    if delta.get("reasoning_content"):
                        yield "pensamiento", delta["reasoning_content"]
                    if delta.get("content"):
                        yield "texto", delta["content"]
                    if opcion.get("finish_reason") == "length":
                        datos["cortada"] = True
        yield "datos", datos
