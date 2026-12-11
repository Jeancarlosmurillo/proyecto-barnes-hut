# Conclusiones de validacion

- El prototipo CPU pasa 21 pruebas, compilacion sintactica y ejecucion del demo.
- Se validan entradas invalidas, gravedad de dos cuerpos, theta=0, centros de masa ponderados y deriva de particula aislada.
- Barnes-Hut theta=0.5 presenta error relativo L2 medido de 0.00434-0.00505 en N=200-2000.
- Se midieron todos los tamaños solicitados. Speedup CPU observado: 0.665x (N=200), 1.602x (N=1000), 2.630x (N=2000). N=5000/10000/20000 no tienen referencia directa; N>=10000 tiene una sola muestra sin warmup.
- La campana de diez repeticiones para todos los tamaños fue cancelada tras ~18 minutos por costo de computo.
- Las fuentes CUDA, Makefile y runner de Colab estan integrados y corregidos estaticamente; no se compilaron ni ejecutaron en este entorno.
- No se certifican precision de ejecucion CUDA, integracion, memoria GPU, sanitizadores ni speedup GPU.
- El prototipo CPU es ejecutable; el alcance CPU/GPU no esta listo para presentarse como implementacion acelerada y validada integralmente hasta correr la campaña en Tesla T4.
