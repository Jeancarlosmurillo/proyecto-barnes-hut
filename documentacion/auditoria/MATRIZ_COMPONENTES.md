# Matriz de componentes (estado en rama de trabajo)

| Componente / archivos | Estado | Evidencia, riesgo o pendiente |
|---|---|---|
| Flujo principal Python: `main.py`, `base/simulacion.py` | Requiere mejora | Demo de diez particulas/100 pasos, sin CLI; dataset no conectado. |
| Particula: `base/particula.py` | Correcto en pruebas | Forma 3D, masa positiva y finitud validadas; cubierto por pruebas agregadas. |
| Generacion/datos: `base/generador.py`, `datos/particulas_iniciales.txt` | Requiere mejora | Generador determinista; archivo de condiciones iniciales no se importa. |
| Fuerza directa CPU: `base/gravedad.py` | Correcto en casos cubiertos | Dos cuerpos/autoexclusion y referencia de theta=0 probados; falta validacion amplia aleatoria. |
| Octree CPU: `base/octree.py` | Requiere mejora | Masa/CM y coincidentes cubiertos; faltan bordes extremos, carga masiva y perfil de memoria RSS. |
| Barnes-Hut CPU: `base/barnes_hut.py` | Correcto en casos cubiertos | theta=0 y theta .5/1 medidos; errores aproximados reportados, no sujetos a 1e-9. |
| Leapfrog CPU: `base/integrador.py` | Requiere mejora | KDK y particula aislada probados; sin estudio de convergencia/estabilidad en varios dt. |
| Energia CPU: `base/simulacion.py` | Requiere mejora | Potencial exacto versus fuerzas potencialmente aproximadas; metricas no separan fuentes de error. |
| CUDA octree: `cuda/octree_cuda.cuh/.cu` | No verificable | Fuente auditada estaticamente; no compilada. Casos .cu preparados para 6/4096/coincidentes. |
| Kernel Barnes-Hut: `cuda/barnes_hut_cuda.cuh/.cu` | No verificable | Double, autoexclusion, criterio cuadratico, pila DFS y CUDA_CHECK; divergencia/accesos/ocupacion requieren GPU. |
| Leapfrog e integracion: `cuda/integrador_cuda.cuh/.cu` | No verificable | KDK en kernels y buffers persistentes; host reconstruye octree por fuerza; transferencias no medidas aqui. |
| Validador CPU/CUDA: `cuda/validar_cuda.cu` | Requiere validacion hardware | Chequeos CPU/GPU y umbral 1e-9; ahora trata valores no finitos como error. Sin build/runtime. |
| Validador Barnes-Hut: `cuda/barnes_hut_cuda.cu` | No verificable | Compara directa contra theta 0/.5/1; theta cero exige 1e-9. Sin build/runtime. |
| Validador octree: `cuda/octree_cuda.cu` | No verificable | Comprueba masa, centroides, permutacion de indices, 4096 y coincidentes. Sin build/runtime. |
| Validador Leapfrog: `cuda/integrador_cuda.cu` | No verificable | Trayectoria de dos cuerpos y momento; sin build/runtime. |
| Benchmark CPU: `pruebas/benchmark_barnes_hut.py` | Correcto para fuerza CPU | Warmup, repeticiones, estadistica, error, streaming CSV; no mide integrador KDK completo. |
| Benchmark CUDA: `cuda/benchmark_cuda.cu` | Requiere validacion hardware | CPU/CUDA, medianas/media/desviacion muestral, etapas y metadata agregadas; sin ejecucion. Orden CPU siempre primero; fases solo promedio. |
| Makefile | Requiere validacion CUDA | Fuentes en `cuda/`, `BLOCK_SIZE` en una macro, `--fmad=false` y `ptxas -v`; no disponible `make`/`nvcc`. |
| Campana Colab: `pruebas/ejecutar_campana_colab.sh` | Requiere validacion Colab | Pide bloques 64/128/256, 2k/5k/10k/20k, 10 pasos/15 reps y guarda log; script no ejecutado. |
| Pruebas Python: `pruebas/test_*.py` | Correcto en ejecucion | 21 pasaron; no sustituyen pruebas CUDA. |
| Theta sweep y medicion CPU: `pruebas/validar_theta.py`, `medir_memoria_cpu.py` | Correcto en ejecucion | Logs/CSV existentes; tracemalloc no equivale a RSS. |
| Agregador experimental: `pruebas/compilar_resultados_auditoria.py` | Correcto en ejecucion | Produce 19 filas con 38 columnas y valores NA explicitados; no datos simulados. |
| MPI / OpenMP / multiprocessing | Incompleto | Directorios vacios; no se implementaron. |
| Dependencias/config: `requirements.txt`, `.gitignore` | Requiere mejora | Python deps fijadas; binarios CUDA ignorados, evidencias/CSV/logs no ignorados. |
| Documentacion: `README.md`, `cuda/README_CUDA.md`, `documentacion/` | Requiere revision tras GPU | Documenta ambos backends y limitaciones; resultado CUDA pendiente. |
| Datos historicos/benchmark | Requiere mejora | CSV CPU antiguo sin entorno; T4 y PTXAS suministrados como linea base, no verificados. |
