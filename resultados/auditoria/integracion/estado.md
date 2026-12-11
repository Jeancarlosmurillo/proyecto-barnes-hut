# Integracion CPU/GPU

El source implementa integracion hibrida: conversion de estado en host, construccion octree CPU, H2D de particulas/nodos/indices, aceleracion en GPU, KDK en device y D2H de posiciones para reconstruir el arbol. El vector de aceleraciones permanece en GPU entre fuerza y kernels KDK. Buffers persistentes se liberan explicitamente.

Revision estatica sin runtime. Quedan por comprobar tamaños/ABI de estructuras host-device, transferencias reales, sincronizacion, errores, consistencia de posiciones/velocidades/aceleraciones y costos por etapa en Tesla T4. Ver `documentacion/pruebas/VALIDACION_CPU_GPU.md`.
