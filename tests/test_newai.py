import hashlib
import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from newai import config, instalar
from newai.historial import Historial
from newai.motor import Motor
from newai.servidor import crear_servidor

ARCHIVO = bytes(range(256)) * 9000


class MotorFalso(BaseHTTPRequestHandler):
    """Imita a llama.cpp: repite lo que le dicen, palabra a palabra."""
    recibido = []
    cortado = threading.Event()

    def log_message(self, *_):
        pass

    def do_GET(self):
        inicio = int(self.headers.get("Range", "bytes=0-")[6:-1])
        datos = {"/archivo": ARCHIVO[inicio:], "/puntero": b"b123\n"}.get(self.path, b"{}")
        self.send_response(206 if inicio else 200)
        self.send_header("Content-Length", str(len(datos)))
        self.end_headers()
        self.wfile.write(datos)

    def do_POST(self):
        cuerpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MotorFalso.recibido.append(cuerpo)
        self.send_response(200)
        self.end_headers()

        def trozo(**d):
            self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
            self.wfile.flush()

        if cuerpo["reasoning_effort"] != "none":
            trozo(choices=[{"delta": {"reasoning_content": "Mmm. "}}])
        texto = cuerpo["messages"][-1]["content"]
        try:
            for palabra in (["bla "] * 2000 if texto == "infinito" else ["Eco: ", texto, " ñ"]):
                trozo(choices=[{"delta": {"content": palabra}}])
                if texto == "infinito":
                    time.sleep(0.005)
            trozo(choices=[{"delta": {}, "finish_reason": "stop"}], timings={"predicted_per_second": 42.04})
            self.wfile.write(b"data: [DONE]\n\n")
        except ConnectionError:
            MotorFalso.cortado.set()


class Pruebas(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.falso = ThreadingHTTPServer(("127.0.0.1", 0), MotorFalso)
        self.url = f"http://127.0.0.1:{self.falso.server_address[1]}"
        self.motor = Motor(config.cargar(), self.url)
        self.historial = Historial(Path(self.tmp.name) / "chats.db")
        self.app = crear_servidor(0, self.motor, self.historial)
        self.puerto = self.app.server_address[1]
        for s in (self.falso, self.app):
            threading.Thread(target=s.serve_forever, daemon=True).start()
        MotorFalso.recibido.clear()
        MotorFalso.cortado.clear()

    def tearDown(self):
        for s in (self.app, self.falso):
            s.shutdown()
            s.server_close()
        self.tmp.cleanup()

    def pedir(self, metodo, ruta, cuerpo=None, **cabeceras):
        c = http.client.HTTPConnection("127.0.0.1", self.puerto, timeout=10)
        c.request(metodo, ruta, json.dumps(cuerpo) if cuerpo is not None else None, cabeceras)
        r = c.getresponse()
        datos = r.read().decode()
        c.close()
        return r.status, datos

    def chat(self, **cuerpo):
        estado, datos = self.pedir("POST", "/api/chat", cuerpo)
        self.assertEqual(estado, 200, datos)
        return [json.loads(l) for l in datos.splitlines()]

    def test_conversacion_completa(self):
        lineas = self.chat(texto="hola", pensar=True)
        ident = lineas[0]["valor"]
        self.assertEqual(lineas[-1], {"tipo": "datos", "valor": {"tokens_s": 42.0}})
        self.chat(texto="otra", conversacion=ident)
        enviados = MotorFalso.recibido[-1]["messages"]
        self.assertEqual([m["role"] for m in enviados], ["system", "user", "assistant", "user"])
        guardados = self.historial.mensajes(ident)
        self.assertEqual(guardados[1], {"rol": "assistant", "texto": "Eco: hola ñ", "pensamiento": "Mmm. "})
        self.assertEqual(guardados[3]["pensamiento"], "")

    def test_parar_corta_el_motor_y_guarda_lo_escrito(self):
        c = http.client.HTTPConnection("127.0.0.1", self.puerto, timeout=10)
        c.request("POST", "/api/chat", json.dumps({"texto": "infinito"}))
        r = c.getresponse()
        r.read(200)
        r.close()
        c.close()
        self.assertTrue(MotorFalso.cortado.wait(5))
        time.sleep(0.2)
        self.assertEqual(self.historial.mensajes(1)[-1]["rol"], "assistant")

    def test_borrar_y_errores(self):
        self.chat(texto="hola")
        self.assertEqual(self.pedir("DELETE", "/api/conversaciones/1")[0], 200)
        self.assertEqual(self.pedir("GET", "/api/conversaciones/1")[0], 404)
        self.assertEqual(self.historial.mensajes(1), [])
        self.assertEqual(self.pedir("POST", "/api/chat", {"texto": "x", "conversacion": 1})[0], 404)
        self.assertEqual(self.pedir("POST", "/api/chat", {"texto": "  "})[0], 400)
        self.assertEqual(self.pedir("POST", "/api/chat", [1])[0], 400)

    def test_otras_webs_no_entran(self):
        self.assertEqual(self.pedir("GET", "/api/conversaciones", Origin="https://malo.example")[0], 403)
        self.assertEqual(self.pedir("GET", "/api/conversaciones", Host="malo.example")[0], 403)
        self.assertEqual(self.pedir("GET", "/../config.json")[0], 404)

    def test_motor_apagado_avisa(self):
        self.motor.url = "http://127.0.0.1:9"
        self.assertEqual(self.motor.estado(), "apagado")
        self.assertEqual(self.chat(texto="hola")[-1]["tipo"], "error")

    def test_contexto_largo_quita_lo_antiguo(self):
        mensajes = [{"rol": r, "texto": f"{i} " + "x" * 20000} for i, r in enumerate(["user", "assistant"] * 6 + ["user"])]
        listos = self.motor.preparar(mensajes)
        self.assertLess(sum(len(m["content"]) for m in listos), 24576 * 3)
        self.assertEqual((listos[0]["role"], listos[1]["role"]), ("system", "user"))
        self.assertTrue(listos[-1]["content"].startswith("12 "))

    def test_descarga_se_reanuda_y_comprueba(self):
        destino = Path(self.tmp.name) / "m.gguf"
        destino.with_name("m.gguf.parcial").write_bytes(ARCHIVO[:1000])
        huella = hashlib.sha256(ARCHIVO).hexdigest()
        instalar.descargar(self.url + "/archivo", destino, len(ARCHIVO), huella)
        self.assertEqual(destino.read_bytes(), ARCHIVO)
        destino.unlink()
        with self.assertRaises(SystemExit):
            instalar.descargar(self.url + "/archivo", destino, len(ARCHIVO), "0" * 64)
        self.assertFalse(destino.exists())

    def test_version_estable_apunta_a_su_compilacion(self):
        versiones = {
            "/latest": {"tag_name": "v1", "assets": [
                {"name": "nightly-tag.txt", "browser_download_url": self.url + "/puntero"}]},
            "/tags/b123": {"tag_name": "b123", "assets": []},
        }
        with mock.patch.object(instalar, "leer_json", lambda url: versiones[url.removeprefix(instalar.GITHUB)]):
            self.assertEqual(instalar.buscar_version()["tag_name"], "b123")
            versiones["/latest"] = {"tag_name": "b99", "assets": []}
            self.assertEqual(instalar.buscar_version()["tag_name"], "b99")


if __name__ == "__main__":
    unittest.main()
