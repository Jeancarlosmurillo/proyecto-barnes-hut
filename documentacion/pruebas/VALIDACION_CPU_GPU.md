# Validacion CPU/GPU

## CPU

La suite Python paso 21/21; `compileall` y `main.py` terminaron correctamente. Fuerza Barnes-Hut CPU medida para N=200, 1000, 2000, 5000, 10000 y 20000. Diez repeticiones en N=2000/5000; una en N=10000/20000. Sweep theta en N=200 contra fuerza directa: theta=0 pasa 1e-9, errores relativos L2 .00505 para .5 y .04157 para 1.0. Ver `resultados/auditoria/benchmarks/` y `resultados/auditoria/validacion/theta_sweep.csv`.

## CUDA/GPU

El ZIP aporto y la rama integra `.cu/.cuh`, Makefile, validadores, benchmark y script Colab. Se auditaron estaticamente. El Makefile mantiene `double`, fuerza `--fmad=false`, define `TAM_BLOQUE` una sola vez y habilita `-Xptxas=-v`; el script hace campaña por 64/128/256.

La compilación y ejecución se realizaron en Colab sobre Tesla T4 con CUDA 13.0. La validación de 20.000 partículas y 10 pasos reportó error máximo cero en aceleraciones, posiciones y velocidades. Se ejecutaron bloques 64/128/256 y se registraron conversiones, octree, H2D/D2H, kernels y total en `resultados/auditoria/benchmarks/benchmark_resultados_estadisticos.csv`. El log completo está en `resultados/auditoria/cuda/colab_campaign_20261211_051250.log`.
