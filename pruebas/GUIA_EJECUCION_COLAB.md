# Ejecutar la campaña CUDA en Google Colab

## 1. Activar GPU

En Colab abre **Entorno de ejecución → Cambiar tipo de entorno de ejecución**, selecciona **GPU** (Tesla T4 si está disponible) y guarda.

## 2. Subir y extraer el paquete

Sube `paquete_campana_colab.zip` con esta celda:

```python
from google.colab import files
uploaded = files.upload()
```

Luego extrae el ZIP:

```python
import zipfile
from pathlib import Path

zip_path = next(iter(uploaded))
project = Path('/content/proyecto-barnes-hut')
project.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_path) as z:
    z.extractall(project)
print('Archivos:', sorted(p.name for p in project.iterdir()))
```

La carpeta debe contener `Makefile`, `cuda/` y `pruebas/ejecutar_campana_colab.sh`.

## 3. Confirmar hardware y herramientas

```bash
%cd /content/proyecto-barnes-hut
!nvidia-smi
!nvcc --version
!make --version
```

Si `nvidia-smi` o `nvcc` falla, vuelve a seleccionar un runtime GPU. No ejecutes la campaña hasta confirmar que ambas herramientas están disponibles.

## 4. Ejecutar

```bash
!bash pruebas/ejecutar_campana_colab.sh
```

El script compila con `--fmad=false` y ejecuta validadores y benchmarks para bloques 64, 128 y 256, tamaños 2.000, 5.000, 10.000 y 20.000, 10 pasos, theta 0.5 y 15 repeticiones. También intenta Memcheck, Racecheck, Initcheck y Synccheck cuando Compute Sanitizer está instalado. La campaña puede tardar; no cierres ni reinicies el runtime mientras corre.

## 5. Descargar evidencia

Al terminar, empaqueta todos los resultados de auditoría:

```python
import shutil
from google.colab import files

results = '/content/proyecto-barnes-hut/resultados/auditoria'
archive = shutil.make_archive('/content/resultados_auditoria_colab', 'zip', results)
files.download(archive)
```

Conserva el log `cuda/colab_campaign_*.log` y el CSV `benchmarks/benchmark_resultados_estadisticos.csv`. Compárteme el ZIP descargado para revisar errores, resultados y actualizar los informes. Si la ejecución se interrumpe, descarga lo que haya en `resultados/auditoria/` antes de que desaparezca el runtime.
