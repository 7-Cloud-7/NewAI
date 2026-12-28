"""Servidor web local: sirve la interfaz y conecta el historial con el motor."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import config
from .motor import ErrorMotor

ARCHIVOS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/estilo.css": ("estilo.css", "text/css"),
}
MAXIMO = 2_000_000


def crear_servidor(puerto, motor, historial, nombre="NewAI"):
    class Peticion(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        # --- Respuestas ---

        def enviar(self, estado, cuerpo, tipo="application/json"):
            if not isinstance(cuerpo, bytes):
                cuerpo = json.dumps(cuerpo, ensure_ascii=False).encode()
            self.send_response(estado)
            self.send_header("Content-Type", f"{tipo}; charset=utf-8")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(cuerpo)

        def permitido(self):
            # Impide que otra página web abierta en el navegador use tu IA o lea tus chats.
            real = self.server.server_address[1]
            locales = {f"127.0.0.1:{real}", f"localhost:{real}"}
            origen = self.headers.get("Origin")
            if self.headers.get("Host") in locales and (not origen or origen in {f"http://{x}" for x in locales}):
                return True
            self.enviar(403, {"error": "Origen no permitido"})
            return False

        def numero(self):
            try:
                return int(self.path.rsplit("/", 1)[1])
            except ValueError:
                return -1

        # --- Rutas ---

        def do_GET(self):
            if not self.permitido():
                return
            if self.path in ARCHIVOS:
                archivo, tipo = ARCHIVOS[self.path]
                self.enviar(200, (config.WEB / archivo).read_bytes(), tipo)
            elif self.path == "/api/estado":
                self.enviar(200, {"estado": motor.estado(), "nombre": nombre})
            elif self.path == "/api/conversaciones":
                self.enviar(200, historial.lista())
            elif self.path.startswith("/api/conversaciones/") and historial.existe(self.numero()):
                self.enviar(200, historial.mensajes(self.numero()))
            else:
                self.enviar(404, {"error": "No existe"})

        def do_DELETE(self):
            if not self.permitido():
                return
            if self.path.startswith("/api/conversaciones/"):
                historial.borrar(self.numero())
                self.enviar(200, {})
            else:
                self.enviar(404, {"error": "No existe"})

        def do_POST(self):
            if not self.permitido():
                return
            if self.path != "/api/chat":
                return self.enviar(404, {"error": "No existe"})
            try:
                tamano = int(self.headers.get("Content-Length", 0))
                if tamano > MAXIMO:
                    return self.enviar(413, {"error": "El mensaje es demasiado largo"})
                datos = json.loads(self.rfile.read(tamano))
                texto = datos["texto"].strip()
                conversacion = datos.get("conversacion")
            except (ValueError, KeyError, AttributeError, TypeError):
                return self.enviar(400, {"error": "Petición no válida"})
            if not texto:
                return self.enviar(400, {"error": "El mensaje está vacío"})
            if conversacion is None:
                conversacion = historial.crear(texto)
            elif not isinstance(conversacion, int) or not historial.existe(conversacion):
                return self.enviar(404, {"error": "Esa conversación ya no existe"})
            historial.anadir(conversacion, "user", texto)
            self.conversar(conversacion, datos.get("pensar") is True)

        def conversar(self, conversacion, pensar):
            """Envía la respuesta según se genera: una línea JSON por trozo."""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            partes = {"texto": [], "pensamiento": []}

            def linea(tipo, valor):
                self.wfile.write((json.dumps({"tipo": tipo, "valor": valor}, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()

            trozos = motor.responder(historial.mensajes(conversacion), pensar)
            try:
                linea("conversacion", conversacion)
                for tipo, valor in trozos:
                    if tipo in partes:
                        partes[tipo].append(valor)
                    linea(tipo, valor)
            except ErrorMotor as e:
                linea("error", str(e))
            except ConnectionError:
                pass  # se pulsó Parar o se cerró la página
            finally:
                trozos.close()  # corta también la generación en el motor
                if partes["texto"]:
                    historial.anadir(conversacion, "assistant", "".join(partes["texto"]), "".join(partes["pensamiento"]))

    return ThreadingHTTPServer(("127.0.0.1", puerto), Peticion)
