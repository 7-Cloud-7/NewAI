"""Mide cuántos tokens por segundo entrena el modelo de la fase 3 en tu gráfica.

Con ese número calculamos cuántas horas costará el entrenamiento y cuántos
textos merece la pena preparar. Datos falsos: solo mide velocidad y memoria.

    py -3 velocidad.py
    py -3 velocidad.py --dim 1024 --capas 24 --cabezas 16 --lotes 2,4,8   # fase 6
"""
import time

from comun import preparar_compilador

preparar_compilador()

import torch  # noqa: E402

from modelo import GPT, Config  # noqa: E402


TAMANO = {}


def medir(lote, compilar=True, pasos=15, calentar=5):
    torch.manual_seed(0)
    c = Config(**TAMANO)
    modelo = GPT(c).cuda()
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-4, fused=True)
    rapido = torch.compile(modelo) if compilar else modelo
    try:
        torch.cuda.reset_peak_memory_stats()
        for i in range(calentar + pasos):
            if i == calentar:
                torch.cuda.synchronize()
                t0 = time.time()
            x = torch.randint(c.vocabulario, (lote, c.contexto + 1), device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, perdida = rapido(x[:, :-1], x[:, 1:])
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        v = pasos * lote * c.contexto / (time.time() - t0)
        print(f"lote {lote:2d}{' compilado' if compilar else '          '}: {v / 1000:5.1f} mil tokens/s, "
              f"{torch.cuda.max_memory_allocated() / 1e9:4.1f} GB", flush=True)
        return v
    except torch.OutOfMemoryError:
        print(f"lote {lote:2d}: no cabe en la gráfica", flush=True)
    finally:
        del modelo, opt, rapido
        torch.cuda.empty_cache()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--capas", type=int, default=14)
    ap.add_argument("--cabezas", type=int, default=12)
    ap.add_argument("--lotes", default="4,8,16")
    a = ap.parse_args()
    TAMANO.update(dim=a.dim, capas=a.capas, cabezas=a.cabezas)
    torch.backends.cuda.matmul.allow_tf32 = True
    m = GPT(Config(**TAMANO))
    print(f"{torch.cuda.get_device_name()} | modelo de {m.parametros() / 1e6:.0f} millones de parámetros\n")
    del m
    mejor = max(filter(None, [medir(int(l)) for l in a.lotes.split(",")]))
    for tokens in (1e9, 2.5e9, 3.4e9, 5e9, 6.8e9):
        print(f"{tokens / 1e9:.1f} mil millones de tokens: {tokens / mejor / 3600:5.1f} horas")


if __name__ == "__main__":
    main()
