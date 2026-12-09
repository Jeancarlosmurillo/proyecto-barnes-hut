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
| MPI | Parcial; prototipo funcional validado | Distribución Morton, payload esencial por rank y leapfrog MPI pasan CI. La raíz reúne partículas, construye el árbol global y prepara todos los payloads; falta distribuir esa construcción y medir comunicación/escalabilidad. |
| C/OpenMP | Parcial; construcción paralela funcional | Se añadió construcción Morton, cálculo paralelo de claves y tareas OpenMP por subárbol; pruebas estructurales, fuerzas theta=0, casos límite e integrador pasan CI. El ordenamiento `qsort` sigue siendo secuencial y falta benchmark repetido y análisis de escalabilidad. |
| CUDA | No incorporado | No hay fuentes CUDA ni notebook versionados. Falta reconstruir e integrar la implementación exigida y validarla en GPU. |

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


## Actualización de auditoría: validación automatizada del 9 de diciembre de 2026

La rama `auditoria-y-correcciones` se validó mediante GitHub Actions en el commit `601f8860b4259594faa3e739464c6b1c305733d1`. La ejecución terminó con ambos jobs exitosos:

- Python/MPI: 23 pruebas de pytest aprobadas; distribución Morton con cuatro procesos superada; simulación MPI con cuatro procesos superada. En la prueba CI de 200 partículas y dos pasos, el error máximo de posición fue 0 y el de velocidad fue aproximadamente 4.34e-18.
- C/OpenMP: compilación con GCC 15.2 y ejecución de las pruebas del octree secuencial, validación Barnes-Hut, gravedad OpenMP e integrador leapfrog.
- Constructor paralelo: para 2.048 partículas, 1, 2, 4 y 8 hilos conservaron 2.048 partículas en hojas, masa total exacta, error de centro de masa 5.551e-17 y error de fuerza 0.
- Casos límite del constructor OpenMP: partículas coincidentes, fronteras de octantes y cúmulo concentrado; los cuatro conteos de hilos pasaron. El máximo error de fuerza observado fue 6.51e-19.
- Integrador leapfrog OpenMP: 100 partículas, 20 pasos, 1, 2, 4 y 8 hilos; error máximo de estado 0 en esta prueba.

Estos resultados acreditan pruebas funcionales pequeñas y automatizadas. **No son una campaña de rendimiento oficial** ni demuestran escalabilidad en hardware del estudiante. Los tiempos breves de CI se consideran diagnósticos, no benchmarks.

### Conservación de energía Python secuencial

Se añadió a CI la ejecución de `pruebas.medir_conservacion_energia` con 100 partículas, 100 pasos, dt=0.001 y theta=0.5. La medición previa registró un error relativo máximo de **2.789604458206e-05**. Se incorporó al script una opción `--tolerancia` para convertir el resultado en una comprobación explícita; el workflow aplica 1e-4 para esta configuración concreta. Esta tolerancia es un criterio de prueba de esa configuración, no una garantía universal para otros tamaños, pasos o valores de theta.

### Validación adicional: energía OpenMP y benchmark exploratorio

Se agregó `c_openmp/prueba_energia_omp.c` al workflow. En una prueba con 64 partículas, 100 pasos, dt=1e-4, theta=0 y cuatro hilos, el error relativo máximo de energía total fue **3.890332e-11**. La prueba tiene un umbral de aceptación de 5e-5 y fue superada.

También se ejecutó `benchmark_octree_omp` como smoke test de CI, con una repetición por tamaño. Resultados del runner de GitHub Actions (no extrapolables al equipo local):

| N | Secuencial (s) | OMP 1 | OMP 2 | OMP 4 | OMP 8 |
|---:|---:|---:|---:|---:|---:|
| 20.000 | 0.006126 | 1.552x | 1.661x | 1.383x | 1.430x |
| 50.000 | 0.015243 | 1.322x | 1.399x | 1.251x | 1.353x |
| 100.000 | 0.034431 | 1.494x | 1.640x | 1.556x | 1.696x |
| 200.000 | 0.078779 | 1.593x | 1.803x | 1.740x | 1.797x |

Estos valores son una única repetición de una máquina virtual de CI. Sirven para comprobar que el benchmark compila, cubre el rango de tamaños solicitado y produce mediciones, pero **no son resultados oficiales**: se necesitan al menos tres repeticiones en el hardware objetivo y metadatos completos del procesador/compilador.

## Estado actualizado y pendientes de entrega

1. **Python secuencial:** ampliar la evidencia de conservación de energía con parámetros y tolerancias justificadas y campañas representativas.
2. **Multiprocessing:** reproducir las mediciones con repeticiones, documentar el hardware y validar los tamaños del enunciado.
3. **MPI:** el prototipo probado evita enviar el árbol completo a cada rank, pero la raíz reúne el conjunto global y construye el árbol/payloads. Falta descentralizar construcción e intercambio remoto y medir bytes, tiempos por fase y escalabilidad 1/2/4/8 ranks.
4. **C/OpenMP:** el constructor Morton ya ejecuta tareas OpenMP en subárboles y sus pruebas funcionales pasan. La ordenación `qsort` es secuencial; falta medir por separado generación de claves, ordenamiento, construcción y fuerzas, y ejecutar el benchmark de 20k a 200k con varias repeticiones. Falta también evidencia de ausencia de carreras con herramienta adecuada.
5. **CUDA:** continúa pendiente; no hay implementación ni notebook versionados ni validación en GPU/compute-sanitizer.
6. **Entrega:** falta completar campañas, consolidar resultados verificables, actualizar el informe de máximo seis páginas y preparar una demostración offline que se haya probado.

Por tanto, el proyecto **no se declara listo para entrega** en esta fecha. La rama contiene avances y pruebas aprobadas, pero siguen abiertos requisitos obligatorios del enunciado, especialmente CUDA y la escalabilidad MPI.


## Revisión del notebook CUDA recuperado

Fecha de revisión: 2026-12-08  
Archivo aportado: Barnes_Hut_CUDA.ipynb (54 celdas de código; metadatos de Colab indican GPU T4).

Se recuperó el notebook original del usuario y se inspeccionaron sus celdas, código y salidas guardadas. El material contiene:

- Pruebas iniciales de disponibilidad de GPU, compilador nvcc y ejecución de un kernel CUDA.
- Estructuras de partículas y cálculo gravitacional directo en GPU para validación inicial.
- Un octree 3D construido mediante funciones recursivas en CPU y almacenado en vectores de nodos e índices de hojas.
- Un kernel CUDA con un hilo por partícula que recorre iterativamente el octree usando una pila local fija.
- Un integrador Leapfrog que calcula aceleraciones en GPU, pero actualiza velocidades y posiciones en CPU.
- Una comparación CPU/CUDA guardada para 100 partículas y 20 pasos: error máximo de posición 1.110223024625e-16 y de velocidad 1.776356839400e-15. También hay una prueba de dos partículas y 100 pasos que imprime la conservación del momento lineal en X.

### Limitaciones observadas en el notebook

1. La construcción del octree ocurre en CPU; no existe construcción del árbol en GPU.
2. No se observa ordenamiento de partículas por clave espacial antes del recorrido ni un árbol aplanado diseñado para acceso coalescente.
3. El recorrido es iterativo, pero usa una pila local por hilo de tamaño fijo (TAM_PILA=256); debe probarse el límite y el comportamiento de desbordamiento.
4. El integrador realiza Kick y Drift en CPU y transfiere datos entre host y dispositivo en cada cálculo de aceleraciones.
5. No hay mediciones separadas con cudaEvent para construcción, ordenamiento, transferencia, recorrido e integración.
6. No hay evidencia guardada de ejecución de compute-sanitizer, ni campañas reproducibles para 20.000–200.000 partículas.
7. La celda de compilación de validacion_cuda.cu registró inicialmente un error por redefinición de main; luego se separaron bibliotecas sin main y la ejecución posterior de la validación CPU/CUDA sí produjo los errores indicados arriba.
8. El notebook incluye una celda que genera una variante de 1.000 partículas, pero no contiene evidencia de que esa variante se haya compilado y ejecutado correctamente.

### Estado tras la recuperación

El notebook ya no se considera perdido: está disponible como fuente de recuperación en la conversación. Sin embargo, no se declara CUDA incorporado al repositorio ni conforme al enunciado. En la rama auditada aún no hay fuentes CUDA versionadas. El siguiente trabajo es separar y corregir las fuentes recuperadas, convertirlas en una implementación reproducible dentro de cuda/, añadir pruebas y temporización por fase, y ejecutar la validación real en una GPU Colab compatible. La etiqueta T4 en los metadatos del notebook y las salidas guardadas no sustituyen una nueva ejecución reproducible.
