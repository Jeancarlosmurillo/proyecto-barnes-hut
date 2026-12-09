# Auditoría del notebook CUDA recuperado

El notebook original Barnes_Hut_CUDA.ipynb fue aportado y revisado el 8 de diciembre de 2026. Contiene 54 celdas de código y metadatos que indican un entorno Colab con GPU T4.

## Código recuperado

- particula_cuda.cu: estructura de partícula en host.
- gravedad_cuda.cu: suma directa de fuerzas en GPU y referencia CPU.
- octree_cuda.cu: construcción recursiva del octree en CPU.
- barnes_hut_cuda.cu: recorrido iterativo del árbol desde un kernel CUDA, un hilo por partícula.
- integrador_cuda.cu: Leapfrog con aceleraciones calculadas en GPU y actualizaciones de estado en CPU.
- validacion_cuda.cu: comparación entre la evolución CPU y CUDA.

## Evidencia guardada

| Prueba | Parámetros | Resultado registrado |
|---|---|---|
| Leapfrog de dos cuerpos | 2 partículas, 100 pasos, dt=0.001, theta=0.5 | Momento total X impreso como 0; distancia final 1.997499051346 |
| Comparación CPU/CUDA | 100 partículas, 20 pasos, dt=0.001, theta=0.5 | Error posición 1.110223024625e-16; error velocidad 1.776356839400e-15 |

Estos valores son salidas guardadas del notebook, no una ejecución repetida durante esta auditoría.

## Brechas frente al enunciado

1. Construcción del octree en CPU, no en GPU.
2. No se observa ordenamiento espacial de partículas ni árbol aplanado preparado para el recorrido GPU.
3. Recorrido iterativo con pila local fija de 256 entradas; falta validación exhaustiva de desbordamiento.
4. Kick/Drift del integrador en CPU; transferencia host-dispositivo en cada cálculo de aceleraciones.
5. No hay cudaEvent para desglosar construcción, ordenamiento, recorrido e integración.
6. No hay salida de compute-sanitizer ni campaña con 20k–200k partículas.
7. Una compilación inicial de validación falló por redefinición de main; la versión corregida separó el código de biblioteca y después registró una comparación CPU/CUDA exitosa.
8. La variante de 1.000 partículas se generó, pero no hay evidencia guardada de su compilación/ejecución.

## Decisión de auditoría

El notebook recupera una base valiosa y evita reconstruir desde cero la primera versión CUDA. No acredita todavía el cumplimiento del requisito CUDA. La rama no debe marcar CUDA como terminada hasta integrar fuentes limpias, añadir pruebas automatizadas y temporización por fase, y ejecutar compute-sanitizer y las pruebas de tamaño en una GPU real compatible.
