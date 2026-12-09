# Auditoría técnica frente al enunciado oficial

Fecha: 2026-12-08  
Rama: `auditoria-y-correcciones`  
Repositorio: `Jeancarlosmurillo/proyecto-barnes-hut`

## Alcance

Revisión estática de los archivos presentes en `main` al crear esta rama. Esta auditoría no equivale a una ejecución de pruebas en el entorno local del estudiante ni en Google Colab. Los tiempos históricos se conservan como antecedentes, no como una campaña nueva reproducida.

## Resumen ejecutivo

| Componente | Estado de auditoría | Hallazgo principal |
|---|---|---|
| Python secuencial | Parcialmente conforme | Hay generación, octree, Barnes-Hut, leapfrog y cálculo de energía. Falta evidencia sistemática de conservación de energía y campañas de tamaño exigido. |
| Python multiprocessing | Parcialmente conforme | Existe representación plana y uso de memoria compartida. Debe verificarse el comportamiento multiplataforma y la medición con 1, 2, 4 y 8 procesos. |
| MPI | No conforme al requisito de distribución espacial | Las versiones inspeccionadas difunden el árbol completo o todos sus arreglos a cada rank mediante `bcast/Bcast`. El enunciado exige particionamiento espacial y entrega selectiva de información remota, sin replicar el árbol completo. |
| C/OpenMP | No conforme al requisito de construcción paralela | `construir_octree()` inserta las partículas con un bucle secuencial. El cálculo de aceleraciones y partes del integrador sí usan OpenMP. |
| CUDA | No incorporado en la rama | El árbol de archivos de la rama no contiene carpeta ni fuentes CUDA ni notebook. Los resultados de sesiones anteriores de Colab no están versionados aquí. |

## Evidencia por requisito

### Requisitos generales

- `base/generador.py` genera posiciones uniformes con semilla fija, velocidades nulas y masa (1/N).
- `base/integrador.py` implementa leapfrog kick-drift-kick y reconstruye el árbol para las aceleraciones nuevas.
- `base/simulacion.py` calcula energía cinética y potencial y reporta el error relativo.
- `pruebas/test_octree.py` contiene pruebas de partículas coincidentes, distribución concentrada, `theta=0` y centro de masa.
- El archivo `datos/particulas_iniciales.txt` tiene siete columnas, pero contiene diez filas; no demuestra por sí solo la campaña de 20.000 a 200.000 partículas.

### MPI

Archivos inspeccionados: `mpi/barnes_hut_mpi.py`, `mpi/simulacion_mpi.py`, `mpi/barnes_hut_mpi_plano.py` y `mpi/simulacion_mpi_plano.py`.

- La variante orientada a objetos hace `comm.bcast((particulas, arbol), root=0)`.
- La variante plana transmite los arreglos completos del árbol a todos los procesos mediante `comm.Bcast`.
- El reparto actual de trabajo es por rangos contiguos de índices de partículas, no por particionamiento espacial documentado.
- Por lo anterior, la validación numérica existente no demuestra el requisito de distribución MPI solicitado.

Corrección necesaria: implementar particionamiento espacial (por ejemplo, clave Morton) y un protocolo de intercambio de nodos/paquetes remotos bajo demanda o por fronteras, conservando únicamente el árbol local y los datos remotos necesarios.

### C/OpenMP

Archivos inspeccionados: `c_openmp/octree.c`, `c_openmp/octree.h`, `c_openmp/gravedad_omp.c` y `c_openmp/integrador_omp.c`.

- `construir_octree` calcula límites y luego inserta cada partícula en un bucle serial.
- `calcular_todas_aceleraciones_omp` paraleliza el recorrido por partícula.
- `paso_leapfrog_omp` paraleliza actualizaciones de partículas, pero invoca la construcción serial del árbol dos veces por paso.

Corrección necesaria: paralelizar la construcción, preferiblemente mediante claves Morton, ordenamiento paralelo y construcción/reducción de nodos; medir por separado construcción y fuerzas.

### CUDA

El enunciado exige árbol aplanado, partículas ordenadas, recorrido no recursivo, reducción de divergencia por warp, mediciones con `cudaEvent` por fase (construcción, ordenamiento, recorrido e integración) y comprobación con `compute-sanitizer`.

La rama inspeccionada no contiene implementación CUDA ni notebook. Los archivos temporales de Colab no se pueden recuperar desde esta rama. La implementación debe reconstruirse y añadirse al repositorio junto con el notebook ejecutado.

## Resultados históricos encontrados

Los archivos existentes contienen, entre otros:

- `resultados/rendimiento_secuencial.csv`: mediciones para 100, 1.000 y 10.000 partículas.
- `resultados/rendimiento_mpi_1000.csv`: mediciones históricas para 1, 2, 4 y 8 procesos con 1.000 partículas y 10 pasos.
- `resultados/rendimiento_openmp_20000.txt`: una medición histórica para 20.000 partículas y un paso.
- `resultados/comparacion_mpi.txt`: varias corridas de MPI y MPI plano.

Estos archivos no constituyen aún una campaña completa reproducible: faltan repeticiones uniformes, metadatos de hardware/compilador/versión, y cobertura de tamaños de hasta 200.000 partículas. Deben preservarse como antecedentes y no mezclarse con mediciones nuevas.

## Riesgos adicionales

- `requirements.txt` no declara `mpi4py` ni dependencias de pruebas/medición específicas de cada entorno.
- Hay ejecutables compilados versionados en `c_openmp/`; conviene retirar binarios generados del control de versiones y conservar fuentes/scripts reproducibles.
- No se encontró un README de uso (el archivo actual está vacío).
- Debe añadirse validación de energía para cada implementación, no solamente para Python secuencial.

## Plan de corrección priorizado

1. Añadir pruebas comunes de física y reproducibilidad: formato de entrada de siete columnas, masas, energía, `theta=0` contra suma directa y distribuciones adversas.
2. Rediseñar MPI con particionamiento espacial y transferencia selectiva de datos remotos.
3. Paralelizar la construcción del octree en C/OpenMP.
4. Reconstruir CUDA con ordenamiento, árbol plano, recorrido iterativo y temporización por fase con `cudaEvent`; ejecutar `compute-sanitizer` en Colab.
5. Ejecutar campañas repetidas para 20k–200k, procesos/hilos 1, 2, 4 y 8, y registrar hardware, versiones, semilla, parámetros y tiempos.
6. Elaborar el informe de máximo seis páginas y preparar el notebook probado y la demostración con distribuciones concentradas.

## Criterio para declarar terminado

No marcar una versión como terminada hasta que: (a) cumpla su requisito de paralelización específico, (b) supere comparación contra referencia directa en casos pequeños, (c) tenga prueba de conservación de energía, y (d) incluya mediciones reproducibles y documentación suficiente para ejecutar y modificar el código sin asistencia externa.


## Actualización de avance: distribución Morton inicial

Se incorporaron posteriormente los módulos:

- `mpi/particion_morton.py`: cálculo de claves Morton 3D, ordenamiento determinista y cálculo de bloques balanceados.
- `mpi/distribucion_morton.py`: empaquetado de partículas en siete columnas, conservación de identificadores y distribución de los bloques ordenados mediante `MPI.Scatterv`.
- `pruebas/test_particion_morton.py` y `pruebas/test_distribucion_morton.py`: pruebas unitarias de claves, particiones, empaquetado y reconstrucción.

Este avance elimina el reparto puramente por índice en la etapa de distribución inicial, pero **no completa el requisito MPI del enunciado**. La simulación existente aún no consume esta distribución y todavía no existe un protocolo de árbol esencial/interacciones remotas. Por tanto, MPI continúa clasificado como parcialmente corregido y no conforme hasta integrar y validar el cálculo gravitacional distribuido.

Las pruebas nuevas están agregadas al repositorio, pero no se registran como superadas porque esta edición mediante GitHub no ejecuta el entorno MPI del proyecto.


### Actualización: prototipo de árbol esencial

Se agregó `mpi/arbol_esencial.py` con un constructor de representación compacta por conjunto de partículas objetivo y una rutina de cálculo de aceleraciones sobre ella. También se agregó `pruebas/test_arbol_esencial.py`, que compara el resultado con el recorrido sobre el octree global para varios valores de theta y un caso de partículas coincidentes.

Estas pruebas están escritas, pero no se han ejecutado en el entorno del proyecto. El prototipo todavía no está conectado al transporte MPI ni al integrador: el árbol fuente se construye centralmente y falta generar/enviar un payload independiente a cada rank. Por tanto, no se declara aún cumplimiento del requisito de árbol esencial distribuido.


### Actualización: servicio MPI y simulación con árbol esencial

Se agregaron:

- `mpi/servicio_arbol_esencial.py`: reúne temporalmente los bloques locales en el rank raíz, genera un payload esencial independiente por rank y distribuye esos payloads con `scatter`. Incluye repartición Morton después del drift.
- `mpi/simulacion_mpi_esencial.py`: integra kick-drift-kick y ofrece comparación final contra el integrador secuencial.

El rank raíz todavía construye el octree global y prepara todos los payloads; por tanto, esta versión evita replicar el octree completo en todos los ranks, pero mantiene un cuello de botella central. No se declara todavía escalabilidad MPI completa ni conformidad final. La ejecución en WSL con varios ranks y las pruebas numéricas siguen pendientes.
