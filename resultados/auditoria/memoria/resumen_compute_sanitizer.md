# Memoria y Compute Sanitizer

## GPU

La campaña Colab del 2026-12-11 se ejecutó en Tesla T4 con CUDA 13.0. El log `../cuda/colab_campaign_20261211_051250.log` registra Memcheck, Racecheck, Initcheck y Synccheck; los cuatro terminaron con `ERROR SUMMARY: 0 errors` (Racecheck no imprimió resumen adicional). No se observaron errores de memoria, carreras, inicialización ni sincronización.

## CPU

`pruebas/medir_memoria_cpu.py --particles 1000` con tracemalloc midio pico rastreado de 2,436,667 bytes, matriz final de aceleraciones de 24,000 bytes y masa de arbol 1. Evidencia: `resultados/auditoria/memoria/cpu_tracemalloc.log`. Tracemalloc observa asignaciones Python/parte de NumPy, no RSS ni heap nativo completo. No se ejecuto perfilador de RSS.

## PTXAS observado

El build Colab confirmó 18/24/54 registros, stack frame Barnes-Hut de 904 bytes y cero spills para los tres bloques. Ver también `resultados/auditoria/cuda/colab_campaign_20261211_051250.log` y `historico_ptxas.md` (la tabla histórica queda separada de la medición actual).
