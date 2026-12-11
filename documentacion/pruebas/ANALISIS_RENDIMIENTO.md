# Analisis de rendimiento

## Mediciones

Entorno: Windows 11, Python 3.13.13, NumPy 2.4.6, theta=0.5, semilla 42.

| N | Warmup | Repes | Mediana arbol (s) | Mediana fuerza BH (s) | Mediana total (s) | Directa (s) | Speedup | Error relativo L2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 1 | 3 | 0.00378 | 0.14230 | 0.14660 | 0.09747 | 0.665x | 0.00505 |
| 1000 | 1 | 3 | 0.02120 | 1.52696 | 1.54804 | 2.48072 | 1.602x | 0.00490 |
| 2000 | 1 | 3 | 0.04528 | 3.64421 | 3.69021 | 9.70360 | 2.630x | 0.00434 |
| 5000 | 1 | 3 | 0.13166 | 13.86650 | 13.99796 | no medido | n/a | no medido |
| 10000 | 0 | 1 | 0.23916 | 31.94942 | 32.18858 | no medido | n/a | no medido |
| 20000 | 0 | 1 | 0.59798 | 80.30786 | 80.90585 | no medido | n/a | no medido |

CSV: `resultados/auditoria/benchmarks/cpu_smoke.csv`, `cpu_2k_5k.csv` y `cpu_10k_20k_single.csv`. Para tamaños altos solo se hizo una medicion sin calentamiento, por lo que no se puede estimar variabilidad. En N=5000 y mayores no se midio fuerza directa por su costo O(N^2).

Campana repetida adicional, un warmup y 10 muestras: N=2000 tuvo total medio 3910.240 ms, mediana 3886.914 ms, desviacion 116.688 ms; N=5000 medio 13946.524 ms, mediana 13930.803 ms, desviacion 84.920 ms. A N=2000 la fuerza directa fue 11179.217 ms (speedup 2.876x, error relativo L2 0.00434); para N=5000 no se midio directa. Datos y log: `resultados/auditoria/benchmarks/repeat10_2k_5k.csv`, `resultados/auditoria/validacion/logs/benchmark_repeat10_2k_5k.log`.

## Limites

Se intento ejecutar 10 repeticiones en los cuatro tamanos; se cancelo tras aproximadamente 18 minutos por costo de computo. Despues se completaron 10 repeticiones en N=2000/5000 y se conservaron muestras unicas para N=10000/20000. El benchmark se modifico para persistir cada fila al terminar un tamaño. El speedup usa una medicion directa dividida por la mediana del total Barnes-Hut (incluye construccion), no es una comparacion estadistica equivalente. No se midieron GPU, transferencias ni kernels Leapfrog.
