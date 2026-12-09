"""Registra la evolución de la energía total durante una simulación.

Ejemplo:
    python -m pruebas.medir_conservacion_energia --particulas 100 --pasos 100

El programa guarda una fila por instante (incluido t=0) en CSV.
No impone una tolerancia universal: el umbral debe justificarse para
el dt, theta y distribución evaluados.
"""
import argparse
import csv
from pathlib import Path

from base.generador import generar_particulas
from base.integrador import paso_leapfrog
from base.simulacion import calcular_energia


def ejecutar(particulas, pasos, dt, theta):
    filas = []

    energia_inicial = calcular_energia(particulas)
    filas.append({
        "paso": 0,
        "tiempo": 0.0,
        "energia_total": energia_inicial,
        "error_relativo": 0.0,
    })

    for paso in range(1, pasos + 1):
        paso_leapfrog(particulas, dt=dt, theta=theta)
        energia = calcular_energia(particulas)
        error = abs(energia - energia_inicial) / max(
            abs(energia_inicial), 1e-15
        )
        filas.append({
            "paso": paso,
            "tiempo": paso * dt,
            "energia_total": energia,
            "error_relativo": error,
        })

    return filas


def main():
    parser = argparse.ArgumentParser(
        description="Medir conservación de energía Barnes-Hut"
    )
    parser.add_argument("--particulas", type=int, default=100)
    parser.add_argument("--pasos", type=int, default=100)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument(
        "--tolerancia", type=float, default=None,
        help="Límite opcional para el error relativo máximo de energía",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("resultados/energia_secuencial.csv"),
    )
    args = parser.parse_args()

    if args.particulas < 2:
        parser.error("--particulas debe ser al menos 2")
    if args.pasos < 1:
        parser.error("--pasos debe ser positivo")
    if args.dt <= 0:
        parser.error("--dt debe ser positivo")
    if args.theta < 0:
        parser.error("--theta no puede ser negativo")
    if args.tolerancia is not None and args.tolerancia <= 0:
        parser.error("--tolerancia debe ser positiva")

    particulas = generar_particulas(
        args.particulas, semilla=42
    )
    filas = ejecutar(
        particulas, args.pasos, args.dt, args.theta
    )

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open(
        "w", newline="", encoding="utf-8"
    ) as archivo:
        escritor = csv.DictWriter(
            archivo,
            fieldnames=[
                "paso", "tiempo", "energia_total",
                "error_relativo"
            ],
        )
        escritor.writeheader()
        escritor.writerows(filas)

    error_maximo = max(
        fila["error_relativo"] for fila in filas
    )
    print(f"Archivo: {args.salida}")
    print(f"Partículas: {args.particulas}")
    print(f"Pasos: {args.pasos}")
    print(f"dt: {args.dt}")
    print(f"theta: {args.theta}")
    print(f"Error relativo máximo de energía: {error_maximo:.12e}")
    if args.tolerancia is not None:
        print(f"Tolerancia configurada: {args.tolerancia:.12e}")
        if error_maximo > args.tolerancia:
            raise SystemExit("FALLO: conservación de energía fuera de tolerancia")
        print("VALIDACION DE CONSERVACION DE ENERGIA SUPERADA")


if __name__ == "__main__":
    main()
