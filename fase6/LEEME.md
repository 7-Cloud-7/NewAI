# Fase 6: el modelo grande

El mismo modelo que en la fase 3, pero más grande: 1.024 de ancho, 24 capas y
16 cabezas, unos 337 millones de parámetros (2,7 veces el de la fase 3).

- Medido en la RTX 3060: 6.900 tokens/s con lote 4 (10,1 GB). El lote 8 no cabe.
- Lee los textos de `datos\fase3`; si se preparan más (`fase3\preparar.py --es ... --en ... --codigo ...`),
  los usa al relanzarlo.
- Calendario WSD: el ritmo sube, se mantiene y solo baja en el último 20 %. Así se puede
  alargar o acortar la meta (`--tokens`) a mitad.

Cada noche: `py -3 entrenar.py --horas 8` en esta carpeta. Guarda en `datos\fase6\modelo.pt`.
Al terminar, el ajuste de la fase 4 se repite sobre este modelo.
