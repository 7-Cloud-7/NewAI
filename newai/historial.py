"""Guarda las conversaciones en un archivo SQLite dentro de datos/."""
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

ESQUEMA = """
CREATE TABLE IF NOT EXISTS conversaciones (
  id INTEGER PRIMARY KEY AUTOINCREMENT, titulo TEXT NOT NULL, actualizada REAL NOT NULL);
CREATE TABLE IF NOT EXISTS mensajes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversacion INTEGER NOT NULL REFERENCES conversaciones(id) ON DELETE CASCADE,
  rol TEXT NOT NULL, texto TEXT NOT NULL, pensamiento TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS por_conversacion ON mensajes(conversacion, id);
"""


class Historial:
    def __init__(self, ruta):
        self.ruta = Path(ruta)
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        with self._bd() as bd:
            bd.executescript(ESQUEMA)

    @contextmanager
    def _bd(self):
        # Una conexión por operación: el servidor atiende cada petición en un hilo.
        bd = sqlite3.connect(self.ruta, timeout=10)
        bd.row_factory = sqlite3.Row
        bd.execute("PRAGMA foreign_keys = ON")
        try:
            with bd:
                yield bd
        finally:
            bd.close()

    def crear(self, primer_mensaje):
        titulo = " ".join(primer_mensaje.split())
        titulo = titulo if len(titulo) <= 60 else titulo[:59].rstrip() + "…"
        with self._bd() as bd:
            return bd.execute("INSERT INTO conversaciones (titulo, actualizada) VALUES (?, ?)",
                              (titulo, time.time())).lastrowid

    def lista(self):
        with self._bd() as bd:
            return [dict(f) for f in bd.execute(
                "SELECT id, titulo, actualizada FROM conversaciones ORDER BY actualizada DESC, id DESC")]

    def existe(self, conversacion):
        with self._bd() as bd:
            return bd.execute("SELECT 1 FROM conversaciones WHERE id = ?", (conversacion,)).fetchone() is not None

    def mensajes(self, conversacion):
        with self._bd() as bd:
            return [dict(f) for f in bd.execute(
                "SELECT rol, texto, pensamiento FROM mensajes WHERE conversacion = ? ORDER BY id", (conversacion,))]

    def anadir(self, conversacion, rol, texto, pensamiento=""):
        with self._bd() as bd:
            bd.execute("INSERT INTO mensajes (conversacion, rol, texto, pensamiento) VALUES (?, ?, ?, ?)",
                       (conversacion, rol, texto, pensamiento))
            bd.execute("UPDATE conversaciones SET actualizada = ? WHERE id = ?", (time.time(), conversacion))

    def borrar(self, conversacion):
        with self._bd() as bd:
            bd.execute("DELETE FROM conversaciones WHERE id = ?", (conversacion,))
