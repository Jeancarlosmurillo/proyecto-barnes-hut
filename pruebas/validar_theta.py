"""Compare aceleraciones Barnes-Hut con la referencia directa."""
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from base.barnes_hut import calcular_todas_barnes_hut
from base.generador import generar_particulas
from base.gravedad import calcular_todas_aceleraciones
from base.octree import construir_octree


def main():
    cantidad = 200
    theta_valores = (0.0, 0.5, 1.0)
    particulas = generar_particulas(cantidad, semilla=42)
    inicio = time.perf_counter()
    referencia = calcular_todas_aceleraciones(particulas)
    tiempo_referencia = time.perf_counter() - inicio
    arbol = construir_octree(particulas)
    filas = []
    for theta in theta_valores:
        inicio = time.perf_counter()
        actual = calcular_todas_barnes_hut(particulas, arbol, theta)
        tiempo = time.perf_counter() - inicio
        diferencia = actual - referencia
        error_rel = np.linalg.norm(diferencia) / max(
            np.linalg.norm(referencia), np.finfo(float).tiny
        )
        error_max = np.max(np.abs(diferencia))
        if theta == 0 and error_max > 1e-9:
            raise AssertionError(f"theta=0 excedio 1e-9: {error_max}")
        filas.append({
            "particles": cantidad,
            "theta": theta,
            "direct_reference_s": tiempo_referencia,
            "barnes_hut_s": tiempo,
            "max_abs_error": error_max,
            "relative_l2_error": error_rel,
            "theta_zero_acceptance": "PASS" if theta == 0 else "not_applicable",
        })

    destino = Path("resultados/auditoria/validacion/theta_sweep.csv")
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("x", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=filas[0].keys())
        escritor.writeheader()
        escritor.writerows(filas)
    for fila in filas:
        print(f"theta={fila['theta']}: max_abs={fila['max_abs_error']:.6e}, "
              f"rel_L2={fila['relative_l2_error']:.6e}, "
              f"BH={fila['barnes_hut_s']:.6f}s")
    print(f"CSV: {destino}")


if __name__ == "__main__":
    main()
