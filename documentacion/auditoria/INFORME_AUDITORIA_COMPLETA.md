# Informe de auditoria completa

## Alcance y resguardo

Se auditaron primero el checkout inicial y su diff; despues, por indicacion del usuario, el ZIP `proyecto_barnes_hut_optimizado (1).zip` de Downloads. El ZIP contenia 12 entradas con fuentes CUDA, validadores, benchmark, Makefile, script Colab, README y una copia `.bak` del validador. La lista se inspecciono antes de extraer; todos los nombres eran archivos planos sin rutas de traversal. Las fuentes fueron integradas bajo `cuda/`, el Makefile en raiz y el script en `pruebas/`. La copia temporal de inspeccion es `_zip_review/`.

Rama inicial `main`, commit base `be60946`. El estado inicial tenia cambios locales en `base/barnes_hut.py`, `base/octree.py`, `pruebas/test_octree.py` y no versionados `pruebas/benchmark_barnes_hut.py`, `resultados/`. Se creo `_initial_backup/` con fuentes/configuracion/datos/resultados, y una worktree local en rama `auditoria-optimizacion-integral`. No se hizo push ni merge; el checkout inicial y su historial permanecen disponibles.

## Inventario final

- Python CPU: `base/particula.py`, `generador.py`, `gravedad.py`, `octree.py`, `barnes_hut.py`, `integrador.py`, `simulacion.py`; `main.py`; datos de ejemplo.
- CUDA: `cuda/octree_cuda.cuh/.cu`, `barnes_hut_cuda.cuh/.cu`, `integrador_cuda.cuh/.cu`, `validar_cuda.cu`, `benchmark_cuda.cu`, `README_CUDA.md`.
- Build/automatizacion: `Makefile`, `pruebas/ejecutar_campana_colab.sh`.
- Pruebas y utilidades: pruebas Python, benchmarks CPU, `validar_theta.py`, `medir_memoria_cpu.py`, agregador CSV.
- Configuracion: `requirements.txt`, `.gitignore`; no hay CI ni proyecto instalable (`pyproject.toml`/setup).
- `mpi/`, `openmp/`, `multiprocessing/`, `informe/` permanecen sin implementacion. El dataset de texto no se carga desde el punto de entrada.

## Arquitectura observada

CPU: generador -> simulacion -> Leapfrog KDK -> construccion octree -> recorrido Barnes-Hut; fuerza directa usada como referencia. CUDA: el host crea una representacion compacta, construye el octree y transfiere particulas/nodos/indices; un hilo por particula recorre el arbol en GPU; kernels KDK actualizan estado en buffers persistentes. El estado vuelve al host para reconstruir el arbol en cada fuerza. La aceleracion permanece en device entre kernels de un paso, evitando un viaje D2H/H2D intermedio. Es una arquitectura hibrida razonable, pero el host/device no fue ejecutado en este entorno.

## Hallazgos y acciones

| ID | Gravedad/estado | Archivo | Hallazgo, impacto y accion |
|---|---|---|---|
| A-01 | Alta, corregido | `base/particula.py` | NaN/Inf en posicion, velocidad y masa podian contaminar todo el estado. Ahora se rechazan. |
| A-02 | Media, corregido | `base/barnes_hut.py`, `integrador.py`, `simulacion.py` | Theta, dt, cantidad y pasos tenian validacion incompleta. Se validan finitud y rangos; theta se comprueba una vez fuera de recursion. |
| A-03 | Alta, corregido | `pruebas/test_gravedad.py`, `test_octree.py`, `test_integrador.py` | Referencia directa sin tests y escasa cobertura de KDK/entradas. Se agregaron casos de dos cuerpos, masas distintas, theta=0, degenerados e integrador. |
| A-04 | Media, corregido | `pruebas/benchmark_barnes_hut.py` | Benchmark inicial de una muestra sobrescribia el CSV historico. Ahora CLI con warmup, medias/medianas/desviacion muestral, limites para referencia directa y escritura streaming en archivo nuevo. |
| A-05 | Alta, corregido en fuente; sin validacion compilada | `cuda/validar_cuda.cu` | La comparacion de aceleraciones podia tratar NaN como error cero porque `NaN > max` es falso. Ahora retorna infinito ante componentes no finitas. Requiere compilar y probar en CUDA. |
| A-06 | Media, corregido | `Makefile`, `pruebas/ejecutar_campana_colab.sh` | El ZIP tenia fuentes en raiz pero el repositorio organiza CUDA en `cuda/`; y el script original validaba 20 pasos, solo benchmarkeaba hasta 10k y usaba 7 repeticiones. Se adapto el build al directorio, se fuerzan `--fmad=false` y `ptxas -v`, y el script pide 10 pasos/15 repeticiones para 2k/5k/10k/20k y bloques 64/128/256. No ejecutable aqui. |
| A-07 | Corregido y verificado en Colab | `cuda/benchmark_cuda.cu` | Faltaban metadatos de GPU/CUDA/NVCC, fecha y carpeta requerida; desviacion era poblacional. Se agregaron metadata, ruta CSV bajo resultados y desviacion muestral. La campaña T4 confirmó el CSV y las fases. |
| A-08 | Resuelto en campaña Colab | CUDA y campana | La campaña en Tesla T4 compiló los tres bloques, validó CPU/GPU y registró fases; el log confirma los sanitizers sin errores. |
| A-09 | Media, requiere optimización futura | CUDA octree/kernel | Nodo y recorrido usan estructuras AoS, DFS divergente y pila local de 225 ints (900 bytes nominales, stack frame observado 904 bytes). La campaña confirmó cero spills; no se redujo `TAM_PILA`. |
| A-10 | Media, pendiente | benchmark CUDA | CPU precede a GPU en todas las repeticiones; el orden puede sesgar por deriva termica. Fases solo informan promedios y el CSV no retiene cada muestra de etapa. Se recomienda alternar orden y guardar muestras crudas en la siguiente iteracion. |
| A-11 | Media, documentado | energia | La energia exacta compara una trayectoria que puede usar fuerza aproximada; mezcla errores de integracion y Barnes-Hut. La documentacion ahora limita la interpretacion. |
| A-12 | Baja, corregido | `README.md`, `requirements.txt` | README inicial vacio; matplotlib sin uso y deps sin version. README integrado CPU/CUDA y deps fijadas al entorno. |
| A-13 | No implementado | `mpi/`, `openmp/`, `multiprocessing/` | Carpetas vacias; sin binarios ni paralelismo CPU. No se presentaron como funciones existentes. |
| A-14 | Media, evidencia historica inconsistente | baseline GPU block128 | Suma de fases 488.874 ms difiere del total informado 489.929 ms por 1.055 ms; la mediana informada es 489.266 ms. Se conserva y marca sin ajustar. |

## Revision algoritmica

CPU y CUDA usan `G=1`, `EPSILON=.01`, aceleracion Newtoniana suavizada y centros de masa ponderados. CUDA replica el criterio de apertura mediante comparacion cuadratica, equivalente para theta >=0, distancia positiva; omite raiz/division solo para decidir apertura, manteniendo la distancia suavizada al calcular fuerza. En hojas se excluye la particula objetivo por indice. Theta=0 recorre el arbol hasta hojas. El octree usa cubo contenedor, orden contiguo de indices, conteo/particion por octante y bucket al llegar a MAX_PROFUNDIDAD/MIN_MITAD. El limite de pila es `1+7*MAX_PROFUNDIDAD` para DFS de ocho hijos.

Riesgos no verificados en compilacion: estabilidad de ejecucion CUDA concreta, stack/ocupacion real por arquitectura, comportamiento de coordenadas extremas que desborden centro/masa ponderada, y sanitizadores. La validacion de octree en `.cu` cubre 6, 4096 y 32 particulas coincidentes, pero no se ejecuto.

## Resultados y limites

Python: 21 pruebas pasaron; `compileall` y demo pasaron. Theta sweep N=200 tiene error maximo 3.55e-15 para theta=0, 4.90e-2 para .5 y 2.80e-1 para 1.0. CPU midio 2k/5k con diez muestras y 10k/20k con muestra unica. Evidencia y limitaciones en `documentacion/pruebas/` y `resultados/auditoria/`.

CUDA quedó **verificado en runtime en Colab** para la campaña ejecutada. La evidencia está en el CSV y log bajo `resultados/auditoria/`; la campaña histórica sigue separada y no se trata como medición nueva.

## Tiempo de auditoria

La inspeccion inicial de checkout se registro como aproximadamente 5 minutos; la ampliacion por el ZIP se hizo despues de la primera entrega. Los tiempos acumulados y la interrupcion del servidor se registran en `documentacion/INFORME_FINAL.md`; no se atribuye como ejecutada la campana GPU ni se afirman 120 minutos exactos.
