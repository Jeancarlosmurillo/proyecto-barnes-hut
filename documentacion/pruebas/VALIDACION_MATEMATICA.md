# Validacion matematica

La formula CPU usa `G=1`, suavizado `EPSILON=0.01`, arrays NumPy `float64` (`dtype=float` en el entorno observado), aceleracion fuente-a-prueba y potencial por pares con el mismo suavizado. Se probaron dos cuerpos con masas distintas, autoexclusion, masa/centro de masa ponderados y Barnes-Hut theta=0 contra fuerza directa.

La suite paso 21/21; incluye una particula aislada con deriva exacta y velocidad constante. El punto de entrada ejecuto 100 pasos: energia inicial -0.7251047319, final -0.7251033345, error relativo 1.93e-6. Esto valida un caso, no demuestra convergencia de orden ni conservacion general para otros dt/theta.

El error relativo L2 de aceleraciones Barnes-Hut theta=0.5 contra referencia fue 0.00505 (N=200), 0.00490 (N=1000) y 0.00434 (N=2000). El umbral `1e-9` no corresponde al error de aproximacion con theta=0.5; no se relajo ninguna asercion. Para theta=0 las pruebas exigen `rtol=1e-12` / `atol=1e-12` o la tolerancia preexistente `1e-10`.

El backend CUDA ahora esta incluido; la precision doble y `--fmad=false` estan configurados en el Makefile, pero no se verificaron por compilacion/ejecucion sin CUDA Toolkit y GPU. La precision demostrada por esta evidencia corresponde al backend CPU.
