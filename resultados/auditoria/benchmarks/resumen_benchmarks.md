# Resumen de benchmarks

## Matriz ejecutada

| Particulas | Theta | Alcance | Repeticiones | Total BH mediana (ms) | Directa (ms) | Estado |
|---:|---:|---|---:|---:|---:|---|
| 200 | 0.5 | Fuerza | 3 + 1 warmup | 146.602 | 97.472 | Completo |
| 1000 | 0.5 | Fuerza | 3 + 1 warmup | 1548.039 | 2480.718 | Completo |
| 2000 | 0.5 | Fuerza | 3 + 1 warmup | 3690.214 | 9703.603 | Completo |
| 5000 | 0.5 | Fuerza | 3 + 1 warmup | 13997.964 | No medida | Completo BH |
| 10000 | 0.5 | Fuerza | 1, sin warmup | 32188.583 | No medida | Una muestra |
| 20000 | 0.5 | Fuerza | 1, sin warmup | 80905.846 | No medida | Una muestra |

La configuracion experimental solicita 2000, 5000, 10000 y 20000; todos se midieron para una evaluacion de fuerza. Se completo una segunda campana de 10 repeticiones para N=2000/5000: medianas 3886.914/13930.803 ms, desviaciones estandar 116.688/84.920 ms, medias 3910.240/13946.524 ms. A N=2000 la fuerza directa fue 11179.217 ms y el speedup 2.876x; a N=5000 no se midio directa. CSV/log: `repeat10_2k_5k.csv` y `../validacion/logs/benchmark_repeat10_2k_5k.log`.

Los CSV por ejecucion estan en este directorio. `resultados_completos.csv` integra mediciones CPU iniciales y repetidas, barrido theta e historial CPU/CUDA suministrado por el usuario.

## Campaña CUDA ejecutada

La campaña Colab se completó el 2026-12-11 en Tesla T4, CUDA runtime/driver 13.0, nvcc 13.0.88. Se ejecutaron 2k/5k/10k/20k partículas, 10 pasos, theta=0.5, calentamiento y 15 repeticiones para cada bloque 64/128/256. El CSV crudo es `benchmark_resultados_estadisticos.csv`; el log completo es `../cuda/colab_campaign_20261211_051250.log`.

Para 20k, las medianas CUDA fueron 473.412 ms (64), 486.020 ms (128) y 479.629 ms (256), con speedups medianos 13.944x, 11.681x y 11.862x, respectivamente. El bloque 64 fue el menor en esta ejecución. La comparación histórica 128 (489.266 ms) no es estrictamente controlada por diferencias de runtime/protocolo, aunque queda como referencia.

## Bloques CUDA e historial

El historial dado reporta Tesla T4, 20k, 10 pasos, theta 0.5, 15 repeticiones: bloque 64 mediana/media 489.516/496.557 ms; 128 489.266/489.937 ms; 256 495.994/501.512 ms. La nueva campaña sí se ejecutó en T4 y se conserva por separado; las condiciones CUDA 13.0 y el protocolo actual deben considerarse al comparar.

El desglose historico del bloque 128 suma 488.874 ms, pero el total desglosado informado fue 489.929 ms y la mediana 489.266 ms. La inconsistencia de 1.055 ms queda senalada, no corregida con cifras inventadas. Ver `resultados_completos.csv`.

## Antes/despues

La unica medicion CPU historica del proyecto (N=1000, total 5146.460 ms) carece de entorno y repeticiones. La medicion nueva (1548.039 ms) tiene otro entorno/protocolo y tres muestras; no se calcula mejora controlada. El historico GPU tampoco se compara con una unica medicion CPU de aceleracion. Ver `comparacion_antes_despues.csv`.

La campaña CPU simultánea se canceló por costo, pero la campaña CUDA completa sí terminó: 12 filas, 36 ejecuciones de configuración acumuladas (15 repeticiones cada una), con fases de conversión, octree, H2D, Barnes-Hut, Leapfrog, D2H y total. Los resultados CUDA no sustituyen las mediciones CPU locales.
