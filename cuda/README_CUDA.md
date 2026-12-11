# Backend CUDA

El backend está compuesto por los fuentes de este directorio y se compila desde el Makefile en la raíz. La arquitectura conserva el octree y su construcción en CPU; kernels CUDA calculan aceleraciones y ejecutan el método Leapfrog Kick-Drift-Kick.

## Flujo e integración

1. La CPU convierte el estado y construye el octree.
2. Partículas, nodos e índices hoja se transfieren H2D.
3. Un hilo por partícula recorre el árbol con DFS y calcula aceleración.
4. Los buffers de estado y aceleraciones permanecen en device; los kernels hacen Kick-Drift y el segundo Kick.
5. El estado vuelve al host para reconstruir el árbol en la siguiente evaluación de fuerzas.

El integrador conserva asignaciones CUDA entre llamadas y las libera mediante `liberar_memoria_cuda_integrador()`. La pila de recorrido usa `TAM_PILA = 7 * MAX_PROFUNDIDAD + 1`; la comprobación de desbordamiento se conserva. No reducir esta capacidad sin una demostración del límite DFS.

## Compilación y pruebas

Desde la raíz, con CUDA Toolkit instalado:

```bash
make clean
make all BLOCK_SIZE=128
make test BLOCK_SIZE=128
make sanitize BLOCK_SIZE=128
```

El Makefile fuerza `--fmad=false` incluso si se sobrescribe `NVCCFLAGS`, agrega diagnóstico `ptxas -v` y define `TAM_BLOQUE` una sola vez. Pruebe `BLOCK_SIZE=64`, `128` y `256`; cada benchmark imprime el tamaño compilado.

Los validadores cubren el octree, partículas coincidentes, comparación CPU/GPU para theta 0, 0.5 y 1, y una trayectoria Leapfrog. La aceptación absoluta CPU/GPU se mantiene en `1e-9` donde corresponde.

## Campaña reproducible en Colab

Con una GPU NVIDIA y Compute Sanitizer disponibles:

```bash
bash pruebas/ejecutar_campana_colab.sh
```

El script registra `nvcc --version`, `nvidia-smi`, salida completa de compilación, pruebas, benchmark y Memcheck. Compila por separado para bloques 64/128/256, valida 20 000 partículas durante 10 pasos y ejecuta 15 repeticiones para 2 000, 5 000, 10 000 y 20 000 partículas. El CSV estadístico se escribe en `resultados/auditoria/benchmarks/benchmark_resultados_estadisticos.csv`; el log de campaña en `resultados/auditoria/cuda/`.

Los resultados reales requieren ejecutar este flujo en Colab. Los datos históricos en `resultados/auditoria/benchmarks/` no son resultados de esta rama.
