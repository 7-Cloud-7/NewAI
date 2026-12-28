"""Mide cuántos tokens por segundo entrena el modelo de la fase 3 en tu gráfica.

Con ese número calculamos cuántas horas costará el entrenamiento y cuántos
textos merece la pena preparar. Datos falsos: solo mide velocidad y memoria.

    py -3 velocidad.py
"""
import time

from comun import preparar_compilador

preparar_compilador()

import torch  # noqa: E402

from modelo import GPT, Config  # noqa: E402


def medir(lote, compilar=True, pasos=15, calentar=5):
    torch.manual_seed(0)
    c = Config()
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
    torch.backends.cuda.matmul.allow_tf32 = True
    m = GPT(Config())
    print(f"{torch.cuda.get_device_name()} | modelo de {m.parametros() / 1e6:.0f} millones de parámetros\n")
    del m
    mejor = max(filter(None, [medir(8, compilar=False), medir(4), medir(8), medir(16)]))
    for tokens in (1e9, 2e9, 2.5e9, 3e9):
        print(f"{tokens / 1e9:.1f} mil millones de tokens: {tokens / mejor / 3600:5.1f} horas")


if __name__ == "__main__":
    main()
