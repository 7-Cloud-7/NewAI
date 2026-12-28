# Fase 1: cómo aprende una red

Ejecuta desde esta carpeta, en orden (solo hace falta NumPy: `py -3 -m pip install numpy`):

1. `py -3 ejemplo_xor.py`: 33 números aprenden XOR con el motor de números sueltos (`valor.py`).
2. `py -3 digitos.py`: una red de 101.770 números aprende a leer dígitos escritos a mano con el motor de matrices (`tensor.py`). Descarga MNIST (11 MB) la primera vez.
3. `py -3 -m unittest pruebas`: comprueba que todas las derivadas son correctas.

La explicación completa está en el documento del plan, sección «Diario de construcción».
