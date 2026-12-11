#include <algorithm>
#include <numeric>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <ctime>
#include <filesystem>
#include <string>

#include "integrador_cuda.cuh"

using Reloj = std::chrono::steady_clock;

static std::vector<ParticulaSimulacion> crear_particulas(int n) {
    std::vector<ParticulaSimulacion> p(n);
    for (int i = 0; i < n; ++i) {
        double x = (i * 37 % 101) / 101.0;
        double y = (i * 67 % 103) / 103.0;
        double z = (i * 97 % 107) / 107.0;
        double masa = 0.5 + (i % 7) * 0.1;
        p[i] = {{x, y, z}, {0.0, 0.0, 0.0}, masa};
    }
    return p;
}

static void aceleraciones_cpu(
    const std::vector<ParticulaSimulacion>& p,
    std::vector<Aceleracion>& a,
    double theta
) {
    std::vector<Particula> datos = convertir_particulas(p);
    int raiz = construir_octree(datos);
    if (raiz < 0) {
        std::fprintf(stderr, "Error construyendo octree CPU\n");
        std::exit(EXIT_FAILURE);
    }

    const int n = static_cast<int>(datos.size());
    a.resize(n);
    for (int i = 0; i < n; ++i) {
        double ax = 0.0, ay = 0.0, az = 0.0;
        const double theta2 = theta * theta;
        int pila[TAM_PILA];
        int pendientes = 0;
        pila[pendientes++] = raiz;

        while (pendientes > 0) {
            int indice = pila[--pendientes];
            const Nodo& nodo = nodos[indice];
            if (nodo.masa_total <= 0.0) continue;

            if (nodo.inicio >= 0) {
                for (int k = 0; k < nodo.cantidad; ++k) {
                    int j = indices_hojas[nodo.inicio + k];
                    if (j == i) continue;
                    double dx = datos[j].posicion[0] - datos[i].posicion[0];
                    double dy = datos[j].posicion[1] - datos[i].posicion[1];
                    double dz = datos[j].posicion[2] - datos[i].posicion[2];
                    double r2 = dx*dx + dy*dy + dz*dz + EPSILON*EPSILON;
                    double f = G * datos[j].masa / (r2 * std::sqrt(r2));
                    ax += f*dx; ay += f*dy; az += f*dz;
                }
                continue;
            }

            double dx = nodo.centro_masa[0] - datos[i].posicion[0];
            double dy = nodo.centro_masa[1] - datos[i].posicion[1];
            double dz = nodo.centro_masa[2] - datos[i].posicion[2];
            const double d2 = dx*dx + dy*dy + dz*dz;
            bool contiene = true;
            for (int e = 0; e < 3; ++e)
                if (std::fabs(datos[i].posicion[e] - nodo.centro[e]) > nodo.mitad)
                    contiene = false;

            const double lado = 2.0 * nodo.mitad;
            bool aproximar = theta > 0.0 && d2 > 0.0 &&
                lado*lado < theta2*d2 && !contiene;
            if (aproximar) {
                double r2 = d2 + EPSILON*EPSILON;
                double f = G*nodo.masa_total/(r2*std::sqrt(r2));
                ax += f*dx; ay += f*dy; az += f*dz;
            } else {
                for (int h = 7; h >= 0; --h) {
                    if (nodo.hijos[h] >= 0) {
                        if (pendientes >= TAM_PILA) {
                            std::fprintf(stderr, "Desbordamiento de pila CPU\n");
                            std::exit(EXIT_FAILURE);
                        }
                        pila[pendientes++] = nodo.hijos[h];
                    }
                }
            }
        }
        a[i] = {ax, ay, az};
    }
}

static void paso_cpu(std::vector<ParticulaSimulacion>& p, double dt, double theta) {
    std::vector<Aceleracion> a;
    aceleraciones_cpu(p, a, theta);
    for (size_t i = 0; i < p.size(); ++i) {
        p[i].velocidad[0] += 0.5*dt*a[i].x;
        p[i].velocidad[1] += 0.5*dt*a[i].y;
        p[i].velocidad[2] += 0.5*dt*a[i].z;
        p[i].posicion[0] += dt*p[i].velocidad[0];
        p[i].posicion[1] += dt*p[i].velocidad[1];
        p[i].posicion[2] += dt*p[i].velocidad[2];
    }
    aceleraciones_cpu(p, a, theta);
    for (size_t i = 0; i < p.size(); ++i) {
        p[i].velocidad[0] += 0.5*dt*a[i].x;
        p[i].velocidad[1] += 0.5*dt*a[i].y;
        p[i].velocidad[2] += 0.5*dt*a[i].z;
    }
}

static double ejecutar_cpu(int n, int pasos, double dt, double theta) {
    auto p = crear_particulas(n);
    auto inicio = Reloj::now();
    for (int i = 0; i < pasos; ++i) paso_cpu(p, dt, theta);
    auto fin = Reloj::now();
    return std::chrono::duration<double, std::milli>(fin-inicio).count();
}

static double ejecutar_cuda(int n, int pasos, double dt, double theta) {
    auto p = crear_particulas(n);
    auto inicio = Reloj::now();
    for (int i = 0; i < pasos; ++i) paso_leapfrog_cuda(p, dt, theta);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto fin = Reloj::now();
    return std::chrono::duration<double, std::milli>(fin-inicio).count();
}

static std::string marca_temporal_local() {
    const std::time_t ahora = std::time(nullptr);
    std::tm calendario{};
    localtime_r(&ahora, &calendario);
    char buffer[32] = {};
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%S%z", &calendario);
    return buffer;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 2000;
    int pasos = argc > 2 ? std::atoi(argv[2]) : 10;
    double theta = argc > 3 ? std::atof(argv[3]) : 0.5;
    int repeticiones = argc > 4 ? std::atoi(argv[4]) : 7;
    const double dt = 0.001;

    if (n < 1 || pasos < 1 || repeticiones < 1 || theta < 0.0 || !std::isfinite(theta)) {
        std::fprintf(stderr, "Uso: %s [particulas] [pasos] [theta] [repeticiones]\n", argv[0]);
        return 1;
    }

    int device = 0;
    int runtime_version = 0;
    int driver_version = 0;
    cudaDeviceProp propiedades{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&propiedades, device));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
    CUDA_CHECK(cudaDriverGetVersion(&driver_version));
    const std::string version_nvcc =
        std::to_string(__CUDACC_VER_MAJOR__) + "." +
        std::to_string(__CUDACC_VER_MINOR__) + "." +
        std::to_string(__CUDACC_VER_BUILD__);

    std::printf("=== BENCHMARK BARNES-HUT CPU VS CUDA ===\n");
    std::printf("Particulas: %d | Pasos: %d | Theta: %.3f | Repeticiones: %d | Bloque: %d\n",
                n, pasos, theta, repeticiones, TAM_BLOQUE);
    std::printf("GPU: %s | CUDA runtime: %d | driver API: %d | NVCC: %s\n",
                propiedades.name, runtime_version, driver_version,
                version_nvcc.c_str());
    std::printf("Calentamiento CPU y CUDA...\n");
    (void)ejecutar_cpu(n, 1, dt, theta);
    (void)ejecutar_cuda(n, 1, dt, theta);
    reiniciar_estadisticas_cuda_integrador();

    std::vector<double> tiempos_cpu, tiempos_cuda;
    EstadisticasCUDAIntegrador acumuladas;
    for (int r = 0; r < repeticiones; ++r) {
        double tcpu = ejecutar_cpu(n, pasos, dt, theta);
        reiniciar_estadisticas_cuda_integrador();
        double tcuda = ejecutar_cuda(n, pasos, dt, theta);
        const auto& e = obtener_estadisticas_cuda_integrador();
        acumuladas.conversion_particulas_ms += e.conversion_particulas_ms;
        acumuladas.construccion_octree_ms += e.construccion_octree_ms;
        acumuladas.transferencia_h2d_ms += e.transferencia_h2d_ms;
        acumuladas.kernel_barnes_hut_ms += e.kernel_barnes_hut_ms;
        acumuladas.kernel_integrador_ms += e.kernel_integrador_ms;
        acumuladas.transferencia_d2h_ms += e.transferencia_d2h_ms;
        acumuladas.tiempo_total_ms += e.tiempo_total_ms;
        tiempos_cpu.push_back(tcpu);
        tiempos_cuda.push_back(tcuda);
        std::printf("Repeticion %d: CPU %.3f ms | CUDA %.3f ms\n", r+1, tcpu, tcuda);
    }

    auto media = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    };
    auto mediana = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t m = v.size() / 2;
        return (v.size() % 2) ? v[m] : 0.5 * (v[m - 1] + v[m]);
    };
    auto desviacion = [&](const std::vector<double>& v) {
        const double m = media(v);
        double suma = 0.0;
        for (double x : v) suma += (x - m) * (x - m);
        const size_t grados_libertad = v.size() > 1 ? v.size() - 1 : 1;
        return std::sqrt(suma / static_cast<double>(grados_libertad));
    };
    const double media_cpu = media(tiempos_cpu);
    const double media_cuda = media(tiempos_cuda);
    const double mediana_cpu = mediana(tiempos_cpu);
    const double mediana_cuda = mediana(tiempos_cuda);
    const double sd_cpu = desviacion(tiempos_cpu);
    const double sd_cuda = desviacion(tiempos_cuda);
    const double speedup = mediana_cuda > 0.0 ? mediana_cpu / mediana_cuda : 0.0;

    std::printf("\n--- RESUMEN ESTADISTICO ---\n");
    std::printf("CPU  | media: %.3f ms | mediana: %.3f ms | desviacion: %.3f ms\n", media_cpu, mediana_cpu, sd_cpu);
    std::printf("CUDA | media: %.3f ms | mediana: %.3f ms | desviacion: %.3f ms\n", media_cuda, mediana_cuda, sd_cuda);
    std::printf("Speedup mediano CPU/CUDA: %.3fx\n", speedup);
    const double divisor = static_cast<double>(repeticiones);
    std::printf("\n--- DESGLOSE PROMEDIO CUDA POR REPETICION ---\n");
    std::printf("Conversion de particulas (CPU): %.3f ms\n", acumuladas.conversion_particulas_ms/divisor);
    std::printf("Construccion del octree (CPU): %.3f ms\n", acumuladas.construccion_octree_ms/divisor);
    std::printf("Transferencias H2D: %.3f ms\n", acumuladas.transferencia_h2d_ms/divisor);
    std::printf("Kernel Barnes-Hut: %.3f ms\n", acumuladas.kernel_barnes_hut_ms/divisor);
    std::printf("Kernels Leapfrog: %.3f ms\n", acumuladas.kernel_integrador_ms/divisor);
    std::printf("Transferencias D2H: %.3f ms\n", acumuladas.transferencia_d2h_ms/divisor);
    std::printf("Tiempo total medido dentro del integrador: %.3f ms\n", acumuladas.tiempo_total_ms/divisor);
    std::printf("Nota: los tiempos de etapas son acumulados; el tiempo total incluye trabajo CPU, transferencias y kernels.\n");

    const std::filesystem::path ruta_csv =
        "resultados/auditoria/benchmarks/benchmark_resultados_estadisticos.csv";
    std::filesystem::create_directories(ruta_csv.parent_path());
    std::ofstream csv(ruta_csv, std::ios::app);
    if (!csv) {
        std::fprintf(stderr, "No se pudo abrir el CSV de benchmarks\n");
        liberar_memoria_cuda_integrador();
        return 1;
    }
    if (csv.tellp() == 0)
        csv << "timestamp_local,gpu_name,cuda_runtime_version,cuda_driver_version,nvcc_version,particulas,pasos,theta,repeticiones,block_size,media_cpu_ms,mediana_cpu_ms,sd_muestral_cpu_ms,media_cuda_ms,mediana_cuda_ms,sd_muestral_cuda_ms,speedup_mediano,conversion_particulas_media_ms,construccion_octree_media_ms,h2d_media_ms,kernel_barnes_hut_media_ms,kernels_leapfrog_media_ms,d2h_media_ms,total_integrador_media_ms\n";
    csv << marca_temporal_local() << ',' << propiedades.name << ','
        << runtime_version << ',' << driver_version << ',' << version_nvcc << ','
        << n << ',' << pasos << ',' << theta << ',' << repeticiones << ',' << TAM_BLOQUE << ','
        << media_cpu << ',' << mediana_cpu << ',' << sd_cpu << ','
        << media_cuda << ',' << mediana_cuda << ',' << sd_cuda << ','
        << speedup << ','
        << acumuladas.conversion_particulas_ms/divisor << ','
        << acumuladas.construccion_octree_ms/divisor << ','
        << acumuladas.transferencia_h2d_ms/divisor << ','
        << acumuladas.kernel_barnes_hut_ms/divisor << ','
        << acumuladas.kernel_integrador_ms/divisor << ','
        << acumuladas.transferencia_d2h_ms/divisor << ','
        << acumuladas.tiempo_total_ms/divisor << '\n';
    std::printf("CSV: %s\n", ruta_csv.string().c_str());
    liberar_memoria_cuda_integrador();
    return 0;
}
