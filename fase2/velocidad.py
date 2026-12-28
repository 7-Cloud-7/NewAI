"""Mide la velocidad de entrenamiento con distintas mejoras, para quedarnos con las que sirven.

Optimizar sin medir es adivinar. Este programa entrena unos pocos pasos con
cada combinación y apunta cuántos tokens por segundo procesa y cuánta memoria
usa. No guarda ningún modelo.

    py -3 velocidad.py
"""
import subprocess
import time

import torch

from modelo import GPT, Config

PASOS, CALENTAR = 40, 10


def otros_programas_en_la_grafica():
    """Si otro programa usa la gráfica, las medidas no valen. Esto lo comprueba."""
    try:
        salida = subprocess.run(["nvidia-smi", "--query-compute-apps=process_name,used_memory",
                                 "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout
        uso = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,clocks.max.sm",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout
        return salida.strip() or "ninguno", uso.strip()
    except OSError:
        return "no se pudo comprobar", ""


def medir(nombre, lote=32, datos_en_grafica=False, compilar=None, contexto=512):
    torch.manual_seed(0)
    c = Config(contexto=contexto)
    modelo = GPT(c).cuda()
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3, fused=True)
    paso_modelo = modelo
    if compilar:
        # torch.compile lee nuestro modelo y genera código de gráfica a medida:
        # junta muchas operaciones pequeñas en una sola (fusión) y, con
        # "reduce-overhead", graba la secuencia entera para repetirla sin que el
        # procesador tenga que dar cada orden por separado.
        paso_modelo = torch.compile(modelo, mode=compilar)
    # Datos falsos del mismo tamaño que los reales: aquí solo medimos velocidad.
    datos = torch.randint(c.vocabulario, (20_000_000,), dtype=torch.int32)
    if datos_en_grafica:
        datos = datos.cuda()
    tokens = lote * contexto

    def un_paso():
        inicio = torch.randint(len(datos) - contexto - 1, (lote,), device=datos.device)
        pos = inicio[:, None] + torch.arange(contexto + 1, device=datos.device)
        trozo = datos[pos].long().cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, perdida = paso_modelo(trozo[:, :-1], trozo[:, 1:])
        opt.zero_grad(set_to_none=True)
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
        return perdida

    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _ in range(CALENTAR):  # los primeros pasos incluyen la compilación: no cuentan
            un_paso()
        torch.cuda.synchronize()
        preparar = time.time() - t0
        t0 = time.time()
        for _ in range(PASOS):
            un_paso()
        torch.cuda.synchronize()
        velocidad = PASOS * tokens / (time.time() - t0)
        memoria = torch.cuda.max_memory_allocated() / 1e9
        print(f"{nombre:<42} {velocidad / 1000:7.0f} mil tokens/s   {memoria:4.1f} GB   "
              f"(arranque {preparar:.0f} s)", flush=True)
        return velocidad
    except Exception as e:  # una mejora que no funciona en este equipo no debe parar el resto
        print(f"{nombre:<42} falló: {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)
        return None
    finally:
        del modelo, opt, paso_modelo, datos
        torch.cuda.empty_cache()


def main():
    assert torch.cuda.is_available(), "Hace falta la gráfica"
    torch.backends.cuda.matmul.allow_tf32 = True
    procesos, uso = otros_programas_en_la_grafica()
    print(f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__}")
    print(f"Otros programas usando la gráfica: {procesos}")
    print(f"Uso y reloj de la gráfica antes de empezar: {uso}\n")
    medir("1. Como entrenamos en la fase 2")
    medir("2. + datos dentro de la gráfica", datos_en_grafica=True)
    medir("3. + lote de 64", lote=64, datos_en_grafica=True)
    medir("4. + torch.compile", datos_en_grafica=True, compilar="default")
    medir("5. + torch.compile y lote de 64", lote=64, datos_en_grafica=True, compilar="default")
    medir("6. + torch.compile reduce-overhead", datos_en_grafica=True, compilar="reduce-overhead")
    print("\nOtra vez el punto de partida, para ver si la gráfica ha cambiado de ritmo:")
    medir("1. Como entrenamos en la fase 2")


if __name__ == "__main__":
    main()
