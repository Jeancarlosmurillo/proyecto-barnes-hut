# Barnes-Hut 3D (CPU, CUDA y variantes paralelas)

Proyecto de gravedad Newtoniana suavizada en 3D. Implementa fuerza directa, octree, Barnes-Hut y Leapfrog Kick-Drift-Kick en Python, además de fuentes CUDA y variantes MPI/OpenMP y multiprocessing incorporadas en `main`.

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

## Backend CUDA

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

El código CUDA procede del ZIP proporcionado y se integró con la estructura del proyecto. La campaña Colab documentada en `resultados/auditoria/cuda/` se ejecutó en Tesla T4; el entorno Windows local necesita CUDA Toolkit y GPU para recompilar CUDA.

## Ejecución rápida en Windows (CPU)

Desde la raíz del repositorio:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
python -m pytest -q
```

## Ejecución CUDA en Colab

Activa un runtime GPU y ejecuta desde la raíz:

```bash
make clean
make test BLOCK_SIZE=128
bash pruebas/ejecutar_campana_colab.sh
```

La campaña prueba bloques 64, 128 y 256, tamaños 2.000/5.000/10.000/20.000, validadores y Compute Sanitizer. Los artefactos quedan en `resultados/auditoria/`.
