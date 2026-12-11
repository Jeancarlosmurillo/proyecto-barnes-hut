# Resumen de validaciones

Fecha local de ejecucion: 2026-12-10. Entorno CPU: Windows 11, Python 3.13.13, NumPy 2.4.6, pytest 9.1.0.

| Validacion | Resultado |
|---|---|
| Pruebas unitarias y de integracion CPU | 21 passed |
| Compilacion sintactica (`compileall`) | Exit code 0 |
| Demo `main.py`, 100 pasos | Exit code 0; energia relativa 1.93e-6 |
| Barnes-Hut theta=0 vs referencia | Pruebas aprobadas con tolerancias del codigo |
| Theta 0.5 error relativo L2 | 0.00505/0.00490/0.00434 en N 200/1000/2000 |
| Sweep theta 0.0/0.5/1.0, N=200 | max abs: 3.55e-15 / 4.90e-2 / 2.80e-1; error L2: 4.09e-16 / 5.05e-3 / 4.16e-2 |
| Benchmark fuerza N 2000/5000/10000/20000 | Ejecutado; hasta 10 repeticiones en N=2000/5000 y una en N=10000/20000 |
| GPU y comparacion H2D/D2H | Ejecutado en Tesla T4; 12 configuraciones y fases registradas |
| Compute Sanitizer | Memcheck, Racecheck, Initcheck y Synccheck sin errores reportados |
| Build Make/CUDA | Compilado para bloques 64, 128 y 256 con `--fmad=false` |

Los logs y CSV estan en `resultados/auditoria/validacion/logs/` y `resultados/auditoria/benchmarks/`. `theta=0` paso el umbral 1e-9. No se atribuye una prueba GPU pasada.
