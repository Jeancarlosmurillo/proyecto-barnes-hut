# Estado CUDA

El backend esta integrado bajo `cuda/`: octree, kernel Barnes-Hut, Leapfrog persistente, validadores y benchmark. Se revisaron kernels, criterios de apertura, pila DFS, alocaciones/copias, sincronizacion/eventos y Makefile. Se corrigieron el path del build, flags obligatorios, metadata del CSV, desviacion muestral, script de campaña y rechazo de aceleraciones no finitas.

Estado de verificacion: **compilada y ejecutada en Colab** sobre Tesla T4, CUDA 13.0 y nvcc 13.0.88. Los bloques 64/128/256 compilaron con `--fmad=false`, ptxas reportó cero spills y las validaciones y sanitizers terminaron sin errores reportados. Evidencia: `colab_campaign_20261211_051250.log`.

La campaña en `pruebas/ejecutar_campana_colab.sh` esta preparada para bloque 64/128/256 y 20k/10 pasos/15 repeticiones, mas N 2k/5k/10k/20k. Requiere Colab con GPU. El ZIP de origen incluia `validar_cuda.cu.bak_criterio_aceleracion`, conservado en este directorio.
