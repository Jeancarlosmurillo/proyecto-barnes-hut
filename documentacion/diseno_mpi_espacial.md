# Diseño de MPI con particionamiento espacial y árbol esencial

Estado: prototipo Morton + árbol esencial implementado; escalabilidad distribuida pendiente  
Rama: `auditoria-y-correcciones`  
Base: requisitos del enunciado oficial del proyecto.

## 1. Problema de la versión actual

Las implementaciones MPI actuales asignan rangos contiguos de índices de partículas y difunden el estado/árbol completo a todos los procesos. Esto paraleliza el cálculo de aceleraciones, pero no cumple la condición de que el espacio se particione y cada proceso reciba solo la información remota que necesita.

No se debe describir la versión actual como MPI espacial ni como árbol esencial.

## 2. Estrategia propuesta

Se propone una distribución espacial mediante claves Morton (Z-order) en 3D y un árbol esencial por proceso.

### Fase A: claves Morton y particionamiento

1. Calcular el bounding cube global de las posiciones.
2. Normalizar cada coordenada al intervalo entero de 21 bits.
3. Intercalar bits x, y, z para producir una clave Morton de 63 bits.
4. Ordenar partículas por clave Morton, manteniendo un identificador global estable.
5. Dividir el arreglo ordenado en rangos contiguos balanceados entre ranks. La primera implementación usa cantidades iguales; una mejora posterior puede ponderar coste por número de nodos/visitas.
6. Cada rank conserva sus partículas objetivo y conoce los intervalos Morton asignados a los demás ranks.

La distribución debe ser determinista para una misma semilla y número de ranks.

### Fase B: árbol local y resúmenes remotos

1. Cada rank construye un octree local con sus partículas asignadas.
2. Se calculan resúmenes de nodos: caja, masa, centro de masa, nivel y rango Morton cubierto.
3. Los resúmenes se intercambian primero entre ranks (metadatos pequeños).
4. Para evaluar la fuerza de una partícula local, se recorre el árbol local y se consultan resúmenes remotos.
5. Si un resumen remoto satisface el criterio de apertura, se usa su masa y centro de masa. Si no satisface el criterio, el rank solicita los hijos/datos de refinamiento necesarios al propietario remoto.
6. Las solicitudes se agrupan por propietario y se intercambian con operaciones colectivas o punto a punto no bloqueantes. Debe evitarse un patrón de mensajes bloqueantes que pueda producir deadlock.
7. Los datos remotos recibidos se almacenan en una caché temporal del paso y se descartan/reconstruyen al cambiar las posiciones.

El árbol completo no se transmite a todos los ranks. Cada rank mantiene el árbol local y los resúmenes/detalles remotos que realmente necesita para las fuerzas de sus partículas.

## 3. Integración leapfrog distribuida

Para cada paso:

1. Calcular aceleraciones de partículas locales usando árbol local + información remota necesaria.
2. Aplicar primer kick y drift a partículas locales.
3. Actualizar posiciones y claves Morton.
4. Reparticionar si las partículas cruzan dominios o si el balance de carga se degrada.
5. Intercambiar partículas migrantes entre propietarios.
6. Reconstruir árboles locales y resúmenes.
7. Calcular aceleraciones nuevas y aplicar segundo kick.

La versión inicial puede reparticionar cada paso para simplificar la corrección; después se puede medir si conviene hacerlo cada varios pasos. Cualquier intervalo de repartición debe conservar el dominio propietario correcto y la validez de la información remota.

## 4. Correctitud y prevención de errores

Pruebas obligatorias:

- Una partícula por rank y casos donde N no sea divisible por el número de procesos.
- N menor que el número de ranks.
- Distribución uniforme reproducible.
- Dos cúmulos densos en colisión.
- Partículas concentradas en un volumen pequeño.
- Partículas coincidentes.
- Comparación de aceleraciones contra la versión secuencial para theta=0 y theta>0.
- Comparación de posiciones y velocidades después de varios pasos.
- Conservación de energía con la misma definición de energía y tolerancia documentada.
- Ejecución con 1, 2, 4 y 8 ranks y más ranks que núcleos físicos.

Métricas que se deben registrar por paso o por campaña:

- Tiempo de generación/lectura y distribución.
- Tiempo de cálculo de claves y ordenamiento Morton.
- Tiempo de construcción del árbol local.
- Tiempo de intercambio de resúmenes y solicitudes remotas.
- Tiempo de recorrido y cálculo de fuerzas.
- Tiempo de migración/repartición.
- Tiempo de integración.
- Bytes enviados/recibidos por rank y total.
- Número de solicitudes remotas, nodos remotos recibidos y tamaño de caché.
- Tiempo total como máximo de los tiempos de los ranks.

## 5. Consideraciones de implementación

- Usar tipos MPI explícitos para claves Morton de 64 bits y arreglos contiguos de partículas.
- Evitar serializar y difundir objetos Python completos dentro de la ruta crítica de medición.
- Mantener identificadores globales para reconstruir el orden original en la validación.
- Separar construcción, comunicación y recorrido para poder medir las fases.
- Para intercambios variables, usar un protocolo en dos etapas: primero intercambiar tamaños y luego los buffers, o usar colectivas variables adecuadas.
- Si se usan operaciones no bloqueantes, completar todas las solicitudes antes de liberar buffers.
- Incluir timeouts/diagnóstico de fase en las pruebas para facilitar el análisis de deadlocks.
- Documentar claramente cualquier replicación de metadatos; los metadatos globales compactos no equivalen a replicar el octree completo.

## 6. Criterio de aceptación

La implementación MPI solo se considerará conforme cuando:

1. La propiedad espacial de partículas se distribuya por claves Morton.
2. Ningún rank reciba ni almacene el octree completo de todos los demás ranks.
3. Las fuerzas y el estado integrado se validen frente a la referencia secuencial.
4. La comunicación y el cálculo se midan por separado.
5. Se documenten resultados para 1, 2, 4 y 8 ranks y el comportamiento con más procesos que núcleos físicos.
6. Se prueben distribuciones no uniformes que desafíen el balanceo de carga.


## 7. Prototipo de árbol esencial compacto

Se añadió `mpi/arbol_esencial.py` como primera implementación del núcleo de selección:

- Recibe el octree fuente global y el conjunto de partículas objetivo de un rank.
- Recorre el criterio de apertura para cada objetivo y calcula la unión de nodos requeridos.
- Conserva los resúmenes de masa/centro de masa de nodos aceptados.
- Conserva las hojas que al menos un objetivo necesita abrir, con posiciones, masas e identificadores globales.
- Aplana la unión en arreglos NumPy y ofrece un recorrido gravitacional sobre esa representación.

Este prototipo permite comprobar la semántica de un árbol esencial por conjunto de objetivos. Aún no constituye la implementación MPI distribuida final: la construcción del octree fuente sigue siendo centralizada en el proceso que invoque el constructor, y falta transportar payloads distintos por rank, integrar la migración de partículas y conectar el cálculo al integrador leapfrog distribuido. La reducción de datos transmitidos debe medirse antes de afirmar una mejora de comunicación.


## 8. Transporte de payloads esenciales e integración leapfrog (prototipo)

Se añadieron dos módulos:

- `mpi/servicio_arbol_esencial.py`: reúne temporalmente los bloques de partículas en el rank raíz, reconstruye el octree fuente y genera un payload esencial diferente para cada rank. Los payloads se distribuyen mediante `scatter`; cada proceso recorre solo el suyo. También incluye recolección y repartición Morton tras el drift.
- `mpi/simulacion_mpi_esencial.py`: integra kick-drift-kick distribuido. Después del drift se reúnen y reparten nuevamente las partículas por Morton, evitando que un rank conserve partículas fuera de su partición espacial.

La implementación evita transmitir el octree completo a todos los procesos, pero todavía centraliza la construcción del árbol fuente y la preparación de todos los payloads en rank 0. Por ello debe tratarse como prototipo funcional de comunicación selectiva, no como solución MPI escalable definitiva. La siguiente mejora debe distribuir la construcción/resúmenes del árbol entre propietarios y atender refinamientos remotos sin reunir todas las partículas en el proceso raíz.

Comando de validación previsto:

```bash
mpirun -np 4 python -m mpi.simulacion_mpi_esencial --particulas 1000 --pasos 10
```

La validación automatizada ya se ejecutó en GitHub Actions con cuatro procesos: distribución Morton y simulación MPI (200 partículas, dos pasos) superadas. El error máximo de posición fue 0 y el de velocidad 4.34e-18 frente a la referencia secuencial en esa configuración. Esta prueba funcional pequeña no acredita escalabilidad ni sustituye campañas con 1, 2, 4 y 8 ranks.


## 9. Validación ejecutada y limitaciones vigentes

En la ejecución CI asociada a la rama `auditoria-y-correcciones` se obtuvieron estos resultados:

- Suite Python: 23 pruebas aprobadas.
- Distribución Morton: ejecución con cuatro procesos superada.
- Simulación con árbol esencial: ejecución con cuatro procesos, 200 partículas y dos pasos superada; error máximo de posición 0 y de velocidad 4.34e-18.

Limitaciones que siguen abiertas:

- Rank 0 reúne los bloques de partículas, construye el octree global y construye todos los payloads esenciales. Los otros ranks no reciben el octree completo, pero la construcción y el empaquetado siguen centralizados.
- La migración/repartición después del drift vuelve a reunir el conjunto global en la raíz.
- No se han registrado bytes comunicados, solicitudes remotas, tiempo por fase ni escalabilidad de 1/2/4/8 ranks.
- La comparación validada es una configuración pequeña de CI; falta probar tamaños grandes y distribuciones adversas.

La siguiente fase debe descentralizar los resúmenes/propiedad de nodos y el refinamiento remoto, medir comunicación y cómputo por separado y validar con más ranks que núcleos. Hasta entonces, describir esta versión como **prototipo MPI espacial funcional**, no como implementación MPI escalable terminada.
