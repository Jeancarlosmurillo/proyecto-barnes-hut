# Arquitectura auditada

Backend CPU: `main.py` -> generador -> simulacion -> Leapfrog -> octree -> aceleraciones Barnes-Hut. `gravedad.py` es referencia directa; energia se calcula por pares.

Backend CUDA aportado por el ZIP: octree construido en host, transferencia de estructuras/particulas, recorrido Barnes-Hut un hilo por particula, Leapfrog KDK con estado/aceleraciones persistentes en device. El host recibe estado para reconstruir el arbol entre fuerzas. Makefile raíz y runner de campaña Colab integrados.

`mpi/`, `openmp/`, `multiprocessing/` siguen vacios; dataset de texto no esta conectado a `main.py`; no hay CI. Las fuentes CUDA y su README estan bajo `cuda/`. Validacion de arquitectura GPU queda pendiente de ejecucion real.
