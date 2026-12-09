# Simulación gravitacional de N cuerpos con Barnes–Hut

Proyecto académico de simulación gravitacional 3D mediante el algoritmo Barnes–Hut, con implementaciones secuencial y paralelas en Python, multiprocessing, MPI y C/OpenMP. La implementación CUDA todavía no está incorporada en esta rama.

## Estado del proyecto

| Componente | Estado actual |
|---|---|
| Python secuencial | Implementado; dispone de pruebas y medición de energía. |
| Python multiprocessing | Implementado; existen validaciones y mediciones históricas que deben reproducirse para el informe final. |
| MPI | Prototipo Morton + árbol esencial integrado y validado en CI. La construcción del árbol fuente sigue centralizada en rank 0; no se debe presentar como solución MPI escalable final. |
| C/OpenMP | Construcción Morton del octree con tareas OpenMP, cálculo de fuerzas e integrador leapfrog. Pruebas funcionales automatizadas; falta campaña de rendimiento reproducible. |
| CUDA | Notebook original recuperado; implementación aún no integrada ni conforme. |

La rama de trabajo de auditoría es `auditoria-y-correcciones`. La rama `main` se mantiene separada.

## Requisitos

- Python 3.13 recomendado.
- GCC con soporte OpenMP para la implementación C.
- Open MPI y `mpi4py` para MPI.
- Dependencias Python declaradas en `requirements.txt`.

## Preparación de Python

En Linux/WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Para ejecutar pruebas y MPI:

```bash
python -m pip install mpi4py
sudo apt-get install -y openmpi-bin libopenmpi-dev
python -m pytest pruebas -v
mpirun --oversubscribe -np 4 python -m mpi.validar_distribucion_morton --particulas 1000
mpirun --oversubscribe -np 4 python -m mpi.simulacion_mpi_esencial --particulas 200 --pasos 2
```

## Python secuencial

Ejecutar el ejemplo:

```bash
python main.py
```

Registrar conservación de energía:

```bash
python -m pruebas.medir_conservacion_energia --particulas 100 --pasos 100 --dt 0.001 --theta 0.5 --salida resultados/energia_secuencial.csv
```

## C/OpenMP

Desde `c_openmp/`, compilar las pruebas con:

```bash
gcc -std=c11 -Wall -Wextra -O2 -fopenmp prueba_octree_omp.c octree_omp.c octree.c gravedad.c -lm -o prueba_octree_omp
./prueba_octree_omp

gcc -std=c11 -Wall -Wextra -O2 -fopenmp prueba_octree_omp_casos.c octree_omp.c octree.c gravedad.c -lm -o prueba_octree_omp_casos
./prueba_octree_omp_casos

gcc -std=c11 -Wall -Wextra -O2 -fopenmp prueba_integrador_omp.c octree_omp.c octree.c gravedad.c gravedad_omp.c integrador.c integrador_omp.c -lm -o prueba_integrador_omp
./prueba_integrador_omp
```

El benchmark de construcción secuencial/OpenMP cubre N=20.000, 50.000, 100.000 y 200.000:

```bash
gcc -std=c11 -Wall -Wextra -O2 -fopenmp benchmark_octree_omp.c octree_omp.c octree.c -lm -o benchmark_octree_omp
./benchmark_octree_omp 3
```

El benchmark debe ejecutarse en el equipo que se documentará como plataforma de medición. Los tiempos de GitHub Actions son pruebas de CI, no resultados oficiales de rendimiento del equipo del estudiante.

## Integración continua

El workflow `.github/workflows/validacion-rama.yml` ejecuta pruebas Python, distribución y simulación MPI con cuatro procesos, y compilación/pruebas C/OpenMP. Los resultados de cada ejecución se consultan en la pestaña **Actions** de GitHub.

## Documentación técnica

- `documentacion/auditoria_tecnica.md`: estado de conformidad y pendientes frente al enunciado.
- `documentacion/diseno_mpi_espacial.md`: arquitectura y limitaciones del prototipo MPI.
- `documentacion/diseno_octree_openmp.md`: diseño de construcción paralela del octree.
- `documentacion/auditoria_cuda_notebook.md`: inventario técnico del notebook CUDA recuperado, evidencia disponible y brechas pendientes.

## Alcance pendiente antes de la entrega

1. Integrar y corregir el código recuperado de `Barnes_Hut_CUDA.ipynb` en `cuda/`; completar la arquitectura exigida, temporización por fases y `compute-sanitizer` en GPU.
2. Mejorar MPI para distribuir construcción/resúmenes y evitar centralizar el árbol global en rank 0.
3. Ejecutar y conservar campañas de rendimiento con repeticiones, hardware, compilador, versiones, semilla y parámetros.
4. Medir conservación de energía y validar cada implementación con criterios explícitos.
5. Preparar el informe final dentro del límite de páginas del enunciado y verificar la demostración offline.

No se considera terminado el proyecto hasta cerrar estos puntos y comprobar todos los criterios del enunciado oficial.
