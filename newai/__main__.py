"""python -m newai           arranca el chat (con el motor de config.json: "qwen" o "propio")
python -m newai instalar   descarga el motor y el modelo
python -m newai medir      mide la velocidad en este ordenador"""
import sys
import time
import webbrowser

from . import config
from .historial import Historial
from .instalar import instalar
from .motor import ErrorMotor, Motor
from .motor_propio import MotorPropio
from .servidor import crear_servidor


def esperar(motor):
    print("Cargando el modelo…", flush=True)
    while (estado := motor.estado()) == "cargando":
        time.sleep(1)
    if estado != "listo":
        raise ErrorMotor("El motor se ha cerrado al cargar. El motivo está en datos/motor.log.")


def medir(motor):
    esperar(motor)
    pruebas = {"corta": "Explica en un párrafo qué es una red neuronal.",
               "larga": "Resume este texto en tres frases:\n" + "El agente leyó otro archivo del proyecto. " * 600}
    for nombre, texto in pruebas.items():
        inicio, primero, datos = time.time(), None, {}
        for tipo, valor in motor.responder([{"rol": "user", "texto": texto}]):
            if tipo == "datos":
                datos = valor
            elif primero is None:
                primero = time.time() - inicio
        print(f"Pregunta {nombre}: empieza a responder en {primero or 0:.1f} s, {datos.get('tokens_s', '?')} tokens/s")


def main():
    accion = sys.argv[1] if len(sys.argv) > 1 else "chat"
    ajustes = config.cargar()
    if accion == "instalar":
        return instalar(ajustes)
    if accion not in ("chat", "medir"):
        raise SystemExit(__doc__)
    motor = MotorPropio(ajustes) if ajustes.get("motor_tipo") == "propio" else Motor(ajustes)
    try:
        motor.arrancar()
        if accion == "medir":
            return medir(motor)
        servidor = crear_servidor(ajustes["puerto"], motor, Historial(config.DATOS / "chats.db"), ajustes["nombre"])
        direccion = f"http://127.0.0.1:{ajustes['puerto']}"
        print(f"{ajustes['nombre']} está en {direccion} (Ctrl+C para cerrar)", flush=True)
        webbrowser.open(direccion)
        servidor.serve_forever()
    except ErrorMotor as e:
        raise SystemExit(str(e))
    except KeyboardInterrupt:
        print("Cerrando…")
    finally:
        motor.parar()


if __name__ == "__main__":
    main()
