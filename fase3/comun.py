"""Ajustes que necesitan los programas de la fase 3 antes de importar torch."""
import importlib.util
import os
from pathlib import Path


def preparar_compilador():
    """torch.compile necesita un compilador de C. triton-windows trae uno pequeño
    (TinyCC), pero si se instaló solo para el usuario no lo encuentra solo."""
    if os.name != "nt" or "CC" in os.environ:
        return
    spec = importlib.util.find_spec("triton")
    if spec and spec.origin:
        tcc = Path(spec.origin).parent / "runtime" / "tcc" / "tcc.exe"
        if tcc.exists():
            os.environ["CC"] = str(tcc)
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # el valor de siempre; silencia un aviso
