# Diseño de construcción paralela del octree en C/OpenMP

Estado: diseño técnico previo a implementación  
Rama: `auditoria-y-correcciones`

## 1. Hallazgo actual

En `c_openmp/octree.c`, `construir_octree` recorre las partículas en un bucle secuencial y llama a `insertar` sobre una estructura de nodos compartida. Paralelizar directamente ese bucle provocaría escrituras concurrentes sobre nodos, hijos, acumuladores de masa/centro de masa y listas de índices. No es correcto añadir simplemente `#pragma omp parallel for` alrededor de la inserción actual.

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
