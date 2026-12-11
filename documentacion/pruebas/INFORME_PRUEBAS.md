# Informe de pruebas

## Entorno

CPU local: Windows 11, Python 3.13.13, NumPy 2.4.6, pytest 9.1.0. La validación CUDA se ejecutó en Colab sobre Tesla T4, CUDA 13.0 y nvcc 13.0.88; el entorno Windows local no dispone de ese toolkit.

## Ejecuciones

| Validacion | Resultado | Evidencia |
|---|---|---|
| Suite ampliada | 21 passed, 0 failed | `python -m pytest -q` |
| Compilacion sintactica Python | Paso | `compileall` codigo 0 |
| Ejecucion `main.py` | Paso, 100 pasos | Energia inicial -0.7251047319; final -0.7251033345; error relativo 1.93e-6 |
| Benchmark smoke N=200,1000 | 1 warmup, 3 repeticiones | `resultados/auditoria/benchmarks/cpu_smoke.csv` |
| Benchmark N=2000,5000 | 1 warmup, 3 repeticiones | `resultados/auditoria/benchmarks/cpu_2k_5k.csv` |
| Benchmark N=10000,20000 | 0 warmups, 1 repeticion | `resultados/auditoria/benchmarks/cpu_10k_20k_single.csv` |
| Benchmark N=2000,5000, 10 repeticiones | 1 warmup | `resultados/auditoria/benchmarks/repeat10_2k_5k.csv`; logs `resultados/auditoria/validacion/logs/benchmark_repeat10_2k_5k.log` |
| Escritura streaming del benchmark | Paso, N=10 | `resultados/auditoria/benchmarks/streaming_smoke.csv` |
| Campana simultanea 2000/5000/10000/20000, 10 repeticiones | No completada | Intento de aproximadamente 18 minutos cancelado por costo de calculo; luego se completaron 10 repeticiones para 2000/5000 y una para 10000/20000. |
| Compilacion/validadores CUDA | Paso en Colab | Tesla T4, CUDA 13.0; validadores CPU/GPU, octree, Barnes-Hut y Leapfrog superados. |
| Campana T4 2k/5k/10k/20k, 10 pasos, 15 repeticiones y bloques 64/128/256 | Paso | `resultados/auditoria/benchmarks/benchmark_resultados_estadisticos.csv`; log CUDA completo. |
| Compute Sanitizer | Paso | Memcheck, Racecheck, Initcheck y Synccheck registrados; 0 errores reportados. |

El benchmark smoke obtuvo speedup CPU directa/Barnes-Hut de 0.665x en N=200 y 1.602x en N=1000; errores relativos L2 5.05e-3 y 4.90e-3. N=2000 dio 2.630x y error 4.34e-3. Son observaciones locales, no garantias generales. Las mediciones de 10000 y 20000 son muestras unicas, sin warmup.

## Pendiente

La validación CUDA se ejecutó en Colab y queda reproducible desde el log y CSV indicados. La comparación con el histórico debe tratarse como orientativa porque la campaña nueva usa CUDA 13.0 y registra el protocolo actual.
