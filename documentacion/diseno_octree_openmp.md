# Diseño de construcción paralela del octree en C/OpenMP

Estado: implementación parcial incorporada y validada funcionalmente  
Rama: `auditoria-y-correcciones`

## 1. Hallazgo inicial y estado actual

La construcción secuencial original permanece en `c_openmp/octree.c`. Se añadió una ruta alternativa en `c_openmp/octree_omp.c`: calcula claves Morton, ordena las entradas y construye subárboles independientes mediante tareas OpenMP. No se paraleliza la inserción sobre un octree mutable compartido.

## 2. Estrategia propuesta: Morton + ordenamiento + construcción por prefijos

Se propone sustituir la inserción concurrente con una estrategia por fases:

1. Calcular el bounding cube de todas las partículas.
2. Calcular en paralelo la clave Morton 3D de cada partícula.
3. Ordenar pares (clave Morton, índice original) usando un algoritmo de ordenamiento paralelo disponible en el entorno de compilación; mantener un desempate estable por índice.
4. Construir el árbol a partir de prefijos de las claves Morton. Los rangos de claves que comparten prefijo pertenecen al mismo nodo espacial.
5. Construir nodos independientes por subárbol/rango en paralelo, sin compartir mutaciones de nodos.
6. Combinar subárboles y reducir masa total y centro de masa de abajo hacia arriba.
7. Aplanar/validar el resultado opcionalmente para comprobar cobertura y consistencia.

La profundidad máxima y el tratamiento de claves idénticas deben estar definidos para evitar subdivisión infinita. Las partículas coincidentes deben permanecer en una hoja con lista de índices, como en la implementación actual.

## 3. Alternativa incremental

Si el ordenamiento paralelo no está disponible, una alternativa temporal es dividir las partículas en bloques, construir un octree privado por hilo y fusionar los árboles. Esta alternativa necesita una rutina de fusión correcta que combine celdas espaciales equivalentes, listas de hojas, masa y centro de masa. No se debe compartir el octree mutable entre hilos durante la inserción.

## 4. Correctitud

La nueva construcción debe comprobar:

- La suma de masas de la raíz coincide con la suma de masas de entrada.
- El centro de masa de la raíz coincide con el centro de masa calculado directamente.
- Cada índice de partícula aparece exactamente una vez en las hojas.
- No hay índices fuera de rango ni nodos inaccesibles.
- Las partículas coincidentes y concentradas no causan recursión infinita.
- Para theta=0, las fuerzas coinciden con la suma directa dentro de la tolerancia numérica.
- Para theta>0, la diferencia se informa mediante error absoluto y relativo.

## 5. Medición

Separar y registrar:

- bounding cube y generación de claves;
- ordenamiento Morton;
- construcción de nodos;
- reducción de masa/centro de masa;
- cálculo de fuerzas;
- paso completo leapfrog.

Ejecutar con 1, 2, 4 y 8 hilos, varias repeticiones por configuración y N en el intervalo de 20.000 a 200.000. Registrar procesador, núcleos físicos, hilos lógicos, compilador, flags, versión de OpenMP y semilla.

## 6. Criterio de aceptación

C/OpenMP no se marcará conforme hasta que la construcción del árbol utilice paralelismo real, se verifique ausencia de carreras (por ejemplo, con una herramienta compatible con el entorno), se superen las pruebas de estructura y fuerzas, y se presenten mediciones repetidas que permitan distinguir el coste de construcción del coste de recorrido.


## 7. Implementación incorporada y validación

La ruta OpenMP está implementada en `c_openmp/octree_omp.c` y expuesta por `octree_omp.h`.

- Calcula límites y claves Morton de 21 bits por eje.
- La generación de claves usa `#pragma omp parallel for`.
- Ordena pares clave/índice con `qsort`; **esta fase sigue siendo secuencial**.
- Construye nodos por rangos de octantes y crea tareas OpenMP para subárboles con al menos 256 partículas.
- Calcula masa y centro de masa en cada nodo.
- Conserva índices en hojas y limita profundidad para tratar claves idénticas/concentraciones.

Pruebas automatizadas en CI:

- 2.048 partículas uniformes, 1/2/4/8 hilos: todas las partículas aparecen en hojas; error de masa 0, centro de masa 5.551e-17 y fuerzas theta=0 idénticas a la referencia.
- Casos de partículas coincidentes, sobre planos de división y en un cúmulo de escala 1e-10: todos superados con 1/2/4/8 hilos.
- Integrador leapfrog, 100 partículas y 20 pasos: el estado final coincidió con la referencia secuencial en las configuraciones probadas.

## 8. Trabajo todavía requerido

- Paralelizar o justificar/mejorar la fase de ordenamiento Morton, que actualmente usa `qsort` secuencial.
- Añadir medición aislada de claves, ordenamiento, construcción y fuerzas.
- Ejecutar `benchmark_octree_omp` para 20k, 50k, 100k y 200k con al menos tres repeticiones en hardware identificado.
- Validar con herramienta de detección de carreras compatible con GCC/OpenMP.
- Añadir pruebas de conservación de energía para la ruta C/OpenMP.
- No extrapolar los tiempos de CI a rendimiento de la máquina objetivo.


## 9. Conservación de energía y benchmark exploratorio

Se incorporó `c_openmp/prueba_energia_omp.c`: 64 partículas, 100 pasos, dt=1e-4, theta=0 y cuatro hilos. Calcula energía cinética y potencial con el mismo suavizado epsilon del integrador. En CI el error relativo máximo observado fue 3.890332e-11, menor que el límite de prueba 5e-5.

El benchmark `benchmark_octree_omp.c` también se ejecutó en CI con una repetición para cada tamaño (20k, 50k, 100k y 200k), obteniendo speedups de construcción entre 1.25x y 1.80x según el tamaño y número de hilos. Son datos exploratorios de una máquina virtual compartida, no una campaña estadística ni una predicción del rendimiento en el equipo objetivo. La campaña oficial debe usar al menos tres repeticiones y registrar el hardware.


En CI se ejecutó una campaña de construcción con tres repeticiones por tamaño y 1/2/4/8 hilos. Speedups medios reportados por el programa: N=20k: 1.063x, 1.047x, 1.109x, 0.987x; N=50k: 1.132x, 1.303x, 1.273x, 1.206x; N=100k: 1.277x, 1.400x, 1.503x, 1.514x; N=200k: 1.300x, 1.415x, 1.537x, 1.571x. El job también pasó una ejecución de los casos límite bajo AddressSanitizer y UndefinedBehaviorSanitizer. Estos datos provienen de una máquina virtual compartida de CI, por lo que no reemplazan la campaña en el equipo objetivo.
