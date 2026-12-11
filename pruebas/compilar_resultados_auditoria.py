"""Assemble raw CPU measurements and supplied history into one audit CSV."""
import csv
from datetime import date
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "resultados/auditoria/benchmarks"
ENV = "Windows 11; Python 3.13.13; NumPy 2.4.6"
FIELDS = [
    "source", "run_date", "hardware", "gpu", "cuda_version", "compiler",
    "precision", "fmad_false", "benchmark_scope", "particles", "steps",
    "theta", "block_size", "repetitions", "warmups",
    "cpu_tree_mean_ms", "cpu_tree_median_ms", "cpu_tree_std_ms",
    "cpu_force_mean_ms", "cpu_force_median_ms", "cpu_force_std_ms",
    "cpu_total_mean_ms", "cpu_total_median_ms", "cpu_total_std_ms",
    "cpu_direct_ms", "cpu_speedup_direct_over_bh", "gpu_conversion_ms",
    "gpu_tree_ms", "gpu_h2d_ms", "gpu_barnes_hut_ms", "gpu_leapfrog_ms",
    "gpu_d2h_ms", "gpu_total_median_ms", "gpu_total_mean_ms", "gpu_speedup",
    "max_abs_error", "relative_l2_error", "notes",
]


def _read(name):
    with (BENCH / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    rows = []
    run_date = date.today().isoformat()
    for name in (
        "cpu_smoke.csv", "cpu_2k_5k.csv", "cpu_10k_20k_single.csv",
        "reproducible_2k_5k.csv", "reproducible_10k_20k.csv",
        "repeat10_2k_5k.csv",
    ):
        for raw in _read(name):
            scale = 1000.0
            rows.append({
                "source": "new_cpu",
                "run_date": run_date,
                "hardware": raw["plataforma"] + "; Python " + raw["python"]
                            + "; NumPy " + raw["numpy"],
                "gpu": "none", "cuda_version": "NA", "compiler": "NA",
                "precision": "float64", "fmad_false": "NA",
                "benchmark_scope": "force_evaluation",
                "particles": raw["particulas"], "steps": 0,
                "theta": raw["theta"], "block_size": "NA",
                "repetitions": raw["repeticiones"], "warmups": raw["warmups"],
                "cpu_tree_mean_ms": float(raw["arbol_media_s"]) * scale,
                "cpu_tree_median_ms": float(raw["arbol_mediana_s"]) * scale,
                "cpu_tree_std_ms": float(raw["arbol_desviacion_s"]) * scale,
                "cpu_force_mean_ms": float(raw["barnes_hut_media_s"]) * scale,
                "cpu_force_median_ms": float(raw["barnes_hut_mediana_s"]) * scale,
                "cpu_force_std_ms": float(raw["barnes_hut_desviacion_s"]) * scale,
                "cpu_total_mean_ms": float(raw["total_barnes_hut_media_s"]) * scale,
                "cpu_total_median_ms": float(raw["total_barnes_hut_mediana_s"]) * scale,
                "cpu_total_std_ms": float(raw["total_barnes_hut_desviacion_s"]) * scale,
                "cpu_direct_ms": float(raw["directa_s"]) * scale if raw["directa_s"] else "",
                "cpu_speedup_direct_over_bh": raw["speedup_directa_vs_bh"],
                "max_abs_error": raw["error_max_abs"],
                "relative_l2_error": raw["error_rel_l2"],
                "notes": f"theta=0.5; seed=42; source CSV={name}",
            })

    historic_cpu = {
        "source": "historical_cpu_project_csv", "run_date": "unknown",
        "hardware": "unknown", "gpu": "none", "cuda_version": "NA",
        "compiler": "NA", "precision": "float64 inferred from NumPy code",
        "fmad_false": "NA", "benchmark_scope": "force_evaluation",
        "particles": 1000, "steps": 0, "theta": 0.5, "block_size": "NA",
        "repetitions": 1, "warmups": "unknown",
        "cpu_tree_median_ms": 59.8422,
        "cpu_force_median_ms": 5086.6182,
        "cpu_total_median_ms": 5146.4604,
        "notes": "historical resultados/rendimiento_secuencial.csv; no environment/repetition metadata",
    }
    rows.append(historic_cpu)

    for raw in _read("../validacion/theta_sweep.csv"):
        bh_s = float(raw["barnes_hut_s"])
        direct_s = float(raw["direct_reference_s"])
        rows.append({
            "source": "new_cpu", "run_date": run_date, "hardware": ENV,
            "gpu": "none", "cuda_version": "NA", "compiler": "NA",
            "precision": "float64", "fmad_false": "NA",
            "benchmark_scope": "theta_accuracy", "particles": raw["particles"],
            "steps": 0, "theta": raw["theta"], "block_size": "NA",
            "repetitions": 1, "warmups": 0,
            "cpu_force_median_ms": bh_s * 1000,
            "cpu_direct_ms": direct_s * 1000,
            "cpu_speedup_direct_over_bh": direct_s / bh_s,
            "max_abs_error": raw["max_abs_error"],
            "relative_l2_error": raw["relative_l2_error"],
            "notes": "deterministic theta sweep, seed=42",
        })

    historic = [
        (64, 489.516, 496.557),
        (128, 489.266, 489.937),
        (256, 495.994, 501.512),
    ]
    for block, median, mean in historic:
        row = {
            "source": "historical_gpu_user_supplied", "run_date": "unknown",
            "hardware": "historical hardware as reported by user",
            "gpu": "Tesla T4 (reported historical)", "cuda_version": "unknown",
            "compiler": "unknown", "precision": "double", "fmad_false": "true",
            "benchmark_scope": "10_step_integrator_campaign", "particles": 20000,
            "steps": 10, "theta": 0.5, "block_size": block,
            "repetitions": 15, "warmups": "unknown",
            "gpu_total_median_ms": median, "gpu_total_mean_ms": mean,
            "notes": "historical summary supplied by user; not re-executed",
        }
        if block == 128:
            row.update({
                "gpu_conversion_ms": 2.521, "gpu_tree_ms": 68.949,
                "gpu_h2d_ms": 23.456, "gpu_barnes_hut_ms": 388.102,
                "gpu_leapfrog_ms": 0.487, "gpu_d2h_ms": 5.359,
                "notes": "phase sum=488.874 ms; separately reported total=489.929 ms; median=489.266 ms; discrepancy retained",
            })
        rows.append(row)

    # Campaña CUDA ejecutada en Colab; conserva una fila por configuración.
    cuda_csv = BENCH / "benchmark_resultados_estadisticos.csv"
    if cuda_csv.exists():
        with cuda_csv.open(newline="", encoding="utf-8") as stream:
            for raw in csv.DictReader(stream):
                rows.append({
                    "source": "new_cuda_colab",
                    "run_date": raw["timestamp_local"].split("T", 1)[0],
                    "hardware": "Colab; Tesla T4",
                    "gpu": raw["gpu_name"],
                    "cuda_version": raw["cuda_runtime_version"],
                    "compiler": f"nvcc {raw['nvcc_version']}",
                    "precision": "double", "fmad_false": "true",
                    "benchmark_scope": "10_step_integrator_campaign",
                    "particles": raw["particulas"], "steps": raw["pasos"],
                    "theta": raw["theta"], "block_size": raw["block_size"],
                    "repetitions": raw["repeticiones"], "warmups": 1,
                    "gpu_conversion_ms": raw["conversion_particulas_media_ms"],
                    "gpu_tree_ms": raw["construccion_octree_media_ms"],
                    "gpu_h2d_ms": raw["h2d_media_ms"],
                    "gpu_barnes_hut_ms": raw["kernel_barnes_hut_media_ms"],
                    "gpu_leapfrog_ms": raw["kernels_leapfrog_media_ms"],
                    "gpu_d2h_ms": raw["d2h_media_ms"],
                    "gpu_total_median_ms": raw["mediana_cuda_ms"],
                    "gpu_total_mean_ms": raw["media_cuda_ms"],
                    "gpu_speedup": raw["speedup_mediano"],
                    "cpu_total_median_ms": raw["mediana_cpu_ms"],
                    "cpu_total_mean_ms": raw["media_cpu_ms"],
                    "notes": "Colab campaign log=colab_campaign_20261211_051250.log; 1 warmup; 15 repetitions",
                })

    target = BENCH / "resultados_completos.csv"
    temp = target.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)
    print(f"rows={len(rows)}; output={target}")
    print(f"columns={len(FIELDS)}")
    print(f"nonfinite_rows={sum(any(isinstance(v, float) and not np.isfinite(v) for v in row.values()) for row in rows)}")


if __name__ == "__main__":
    main()
