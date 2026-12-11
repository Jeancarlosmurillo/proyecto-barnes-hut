# Barnes–Hut 3D (CPU)

Prototipo Python de gravedad Newtoniana suavizada en 3D. Implementa una referencia de fuerza directa, un octree y Barnes–Hut, además de integración Leapfrog Kick–Drift–Kick. El estado actual es **solo CPU**: `cuda/`, `mpi/`, `openmp/` y `multiprocessing/` no contienen implementaciones.

## Requisitos y ejecución

Requiere Python 3.11 o posterior (coherente con NumPy 2.4.6 fijado en `requirements.txt`). Instala las dependencias declaradas y ejecuta desde la raíz:

```powershell
python -m pip install -r requirements.txt
python main.py
python -m pytest -q
```

Para validar theta contra la referencia y medir asignaciones rastreadas de CPU:

```powershell
python pruebas/validar_theta.py
python pruebas/medir_memoria_cpu.py --particles 1000
```

`main.py` genera diez partículas reproducibles con semilla 42, ejecuta 100 pasos y muestra el cambio de energía. El archivo `datos/particulas_iniciales.txt` es un ejemplo de datos y aún no se carga automáticamente.

## Benchmark CPU

```powershell
python pruebas/benchmark_barnes_hut.py --sizes 2000 5000 10000 20000 --warmups 2 --repetitions 10
```

Registra mediana, media y desviación estándar de construcción, fuerza Barnes–Hut y suma de etapas. La referencia directa O(N²) se mide hasta `--direct-max` (por defecto 2000); para tamaños mayores quedan en blanco el speedup y el error contra referencia. Se crea un CSV nuevo bajo `resultados/`; `--output` permite elegir una ruta y falla si el archivo ya existe. No compara CPU con GPU.

## Modelo numérico

`G=1`, `EPSILON=0.01`, posiciones en unidades arbitrarias y masas positivas. `theta=0` recorre el árbol hasta hojas y produce interacción directa. Para `theta>0`, Barnes–Hut aproxima nodos lejanos; el resultado y la conservación de energía dependen de theta y dt. El indicador de energía compara una energía calculada exactamente al inicio y al final, y no separa por sí solo error de integración y error de aproximación.

## Archivos

- `base/`: partículas, generador, gravedad, octree, Barnes–Hut, integrador y simulación.
- `pruebas/`: validación automatizada y benchmark de CPU.
- `datos/`: ejemplo de condiciones iniciales.
- `resultados/`: mediciones; conservar los CSV históricos.
- `documentacion/`: auditoría, cambios y evidencias de validación.

## Backend CUDA (fuente incluida)

El backend opcional está en `cuda/`; la compilación usa el Makefile de la raíz. Requiere GPU NVIDIA y CUDA Toolkit:

```bash
make clean
make all BLOCK_SIZE=128
make test BLOCK_SIZE=128
```

La compilación conserva aritmética `double` y fuerza `--fmad=false`. `BLOCK_SIZE` admite 64, 128 o 256 sin duplicar la macro en `NVCCFLAGS`. La campaña en Colab guarda logs bajo `resultados/auditoria/cuda/` y métricas bajo `resultados/auditoria/benchmarks/`:

```bash
bash pruebas/ejecutar_campana_colab.sh
```

El código CUDA procede del ZIP proporcionado y se integró con la estructura de esta rama. Aún no se ha compilado ni ejecutado en este equipo local, que carece de CUDA; la validación en Colab sigue pendiente.
