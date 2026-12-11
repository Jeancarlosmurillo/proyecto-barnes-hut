# Resumen ejecutivo

La primera copia del repositorio solo contenia el backend CPU; las carpetas CUDA y paralelas estaban vacias. El usuario luego proporciono un ZIP con fuentes CUDA, validadores, benchmark, Makefile y script para Colab. El código fue integrado en la rama local `auditoria-optimizacion-integral` y auditado estaticamente. La copia inicial queda en `_initial_backup/`; no hubo push ni merge.

En CPU se corrigieron entradas no finitas, parametros invalidos y se ampliaron pruebas/benchmarks/documentacion. Las pruebas Python pasan 21/21, el demo termina y se midieron aceleraciones para N=200 a 20000. Se incorporo un theta sweep; theta=0 cumple error maximo 3.55e-15. Se midio con tracemalloc un pico de 2.44 MB para el caso CPU N=1000, que no representa RSS.

Tambien se corrigieron estaticamente el Makefile y script Colab: ahora usan el layout `cuda/`, conservan `double`/`--fmad=false`, imprimen metadata y ptxas, solicitan bloques 64/128/256, 10 pasos y 15 repeticiones para N=2k/5k/10k/20k, y guardan logs/CSV dentro de `resultados/auditoria/`.

**CUDA sí se compiló y ejecutó en Colab.** La campaña usó Tesla T4, CUDA 13.0, 10 pasos, theta=0.5, 15 repeticiones y bloques 64/128/256 en 2k/5k/10k/20k. Los validadores CPU/GPU, octree, Barnes-Hut y Leapfrog pasaron; los cuatro sanitizers reportaron cero errores. CSV y log están conservados en `resultados/auditoria/`.
