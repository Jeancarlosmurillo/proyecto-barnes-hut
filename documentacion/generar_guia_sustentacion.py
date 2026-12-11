from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUT = Path(r"C:\Users\JeanCa\Downloads\Guia_Sustentacion_Barnes_Hut.docx")


def shade(cell, color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color)
    tc_pr.append(shd)


def set_cell_text(cell, text, bold=False, color=None):
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(str(text))
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def table(doc, headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    for i, h in enumerate(headers):
        set_cell_text(t.rows[0].cells[i], h, True, "FFFFFF")
        shade(t.rows[0].cells[i], "1F4E78")
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value)
    doc.add_paragraph()


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)


def numbered(doc, text):
    p = doc.add_paragraph(style="List Number")
    p.add_run(text)


doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(0.7)
sec.bottom_margin = Inches(0.7)
sec.left_margin = Inches(0.8)
sec.right_margin = Inches(0.8)
doc.styles["Normal"].font.name = "Aptos"
doc.styles["Normal"].font.size = Pt(10.5)
doc.styles["Heading 1"].font.color.rgb = RGBColor(31, 78, 121)
doc.styles["Heading 2"].font.color.rgb = RGBColor(47, 84, 150)

header = sec.header.paragraphs[0]
header.text = "GUÍA DE SUSTENTACIÓN · PROYECTO BARNES-HUT"
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
header.runs[0].font.size = Pt(8)
footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
footer.add_run("Proyecto Barnes-Hut · Evidencia registrada en el repositorio").font.size = Pt(8)

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run("GUÍA DE SUSTENTACIÓN\nPROYECTO BARNES-HUT")
r.bold = True
r.font.size = Pt(24)
r.font.color.rgb = RGBColor(31, 78, 121)
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run("Auditoría integral, optimización y validación CPU/CUDA")
r.italic = True
r.font.size = Pt(13)
table(doc, ["Dato", "Información"], [
    ("Rama final", "main"),
    ("Commit de integración", "d35ea4b"),
    ("GPU de campaña", "Tesla T4"),
    ("CUDA / NVCC", "CUDA 13.0 / nvcc 13.0.88"),
    ("Estado", "Integrado en main y preparado para sustentación"),
])

doc.add_heading("1. Mensaje central para iniciar", level=1)
p = doc.add_paragraph()
p.add_run("Frase recomendada: ").bold = True
p.add_run("El proyecto implementa una simulación gravitacional de N cuerpos con Barnes-Hut. Construye un octree, agrupa partículas mediante centros de masa y usa Leapfrog Kick-Drift-Kick para integrar el movimiento. Se auditó el repositorio completo, se corrigieron validaciones y herramientas, se verificó CUDA en una Tesla T4 y se conservaron resultados reproducibles.")

doc.add_heading("2. Problema y algoritmo", level=1)
doc.add_paragraph("Calcular directamente todas las interacciones gravitacionales cuesta O(N²). Barnes-Hut organiza el espacio en un octree tridimensional y trata grupos suficientemente lejanos como una masa equivalente; el costo esperado se aproxima a O(N log N), dependiendo de la distribución y de theta.")
bullet(doc, "Theta=0 fuerza el recorrido exacto; theta mayor reduce trabajo y aumenta la aproximación.")
bullet(doc, "La fuerza usa double, suavizado epsilon y autoexclusión de la partícula objetivo.")
bullet(doc, "Cada nodo mantiene masa total, centro de masa, límites espaciales e hijos.")

doc.add_heading("3. Arquitectura final", level=1)
table(doc, ["Componente", "Responsabilidad", "Evidencia"], [
    ("base/", "Partícula, gravedad, octree, Barnes-Hut, Leapfrog y simulación CPU", "21 pruebas Python"),
    ("cuda/", "Octree, kernels, integrador, validadores y benchmark CUDA", "Campaña Tesla T4 y sanitizers"),
    ("c_openmp/", "Implementación C/OpenMP", "Fuentes y resultados en main"),
    ("mpi/", "Variantes distribuidas y perfilado MPI", "Fuentes y resultados en main"),
    ("multiprocessing/", "Variantes paralelas con procesos", "Fuentes y resultados en main"),
    ("pruebas/", "Pruebas, benchmark, theta y runner Colab", "pytest.ini y scripts"),
    ("documentacion/ y resultados/", "Informes, CSV, logs y evidencias", "INFORME_FINAL.md"),
])

doc.add_heading("4. Flujo de ejecución", level=1)
for item in [
    "Generar o cargar partículas con posición, velocidad y masa.",
    "Construir el octree por subdivisión espacial.",
    "Calcular masa total y centro de masa de cada nodo.",
    "Recorrer el árbol y decidir abrir o aproximar cada nodo usando theta.",
    "Aplicar Kick, Drift y Kick; reconstruir el árbol después del desplazamiento.",
    "En CUDA, transferir datos al dispositivo y mantener aceleraciones en GPU entre kernels cuando corresponde.",
]:
    numbered(doc, item)

doc.add_heading("5. Cambios implementados", level=1)
table(doc, ["Área", "Cambio defendible"], [
    ("Validación", "Rechazo de posiciones, velocidades, masas, theta, dt, pasos y cantidades inválidas."),
    ("CPU", "Pruebas de gravedad, coincidentes, masas heterogéneas, octree, theta=0 y Leapfrog."),
    ("CUDA", "Fuentes integradas, Makefile con BLOCK_SIZE y --fmad=false, validadores y benchmark."),
    ("Validador", "NaN/Inf ya no puede convertirse silenciosamente en error máximo cero."),
    ("Benchmark", "Calentamiento, 15 repeticiones, media, mediana, desviación muestral y fases."),
    ("Reproducibilidad", "Logs completos, CSV, runner Colab y configuración pytest."),
])

doc.add_heading("6. Resultados medidos", level=1)
doc.add_paragraph("Campaña ejecutada en Tesla T4 con CUDA 13.0, 10 pasos, theta=0.5, calentamiento y 15 repeticiones por configuración.")
table(doc, ["Partículas", "Bloque", "Mediana CUDA (ms)", "Speedup mediano"], [
    ("2.000", "64", "82,806", "2,837×"), ("2.000", "128", "89,216", "2,737×"), ("2.000", "256", "90,948", "2,624×"),
    ("5.000", "64", "137,533", "6,119×"), ("5.000", "128", "129,899", "6,512×"), ("5.000", "256", "132,408", "6,382×"),
    ("10.000", "64", "279,133", "8,047×"), ("10.000", "128", "274,378", "8,177×"), ("10.000", "256", "281,652", "8,107×"),
    ("20.000", "64", "473,412", "13,944×"), ("20.000", "128", "486,020", "11,681×"), ("20.000", "256", "479,629", "11,862×"),
])
doc.add_paragraph("En esta ejecución concreta, el bloque 64 fue el más rápido para 20.000 partículas. No debe presentarse como una regla universal: depende de GPU, driver, CUDA, datos y protocolo.")

doc.add_heading("7. Validación y memoria", level=1)
table(doc, ["Prueba", "Resultado"], [
    ("Suite Python", "21 passed"),
    ("CPU/GPU, 20.000 partículas, 10 pasos", "Superada; error máximo reportado 0 en aceleración, posición y velocidad"),
    ("Octree CUDA", "Superada; masa, centro, 4096 partículas y coincidentes"),
    ("Barnes-Hut CUDA", "Superada; theta 0.0, 0.5 y 1.0"),
    ("Leapfrog CUDA", "Superada; trayectoria de dos cuerpos y momento"),
    ("Memcheck", "0 errors"),
    ("Racecheck", "0 hazards, 0 errors, 0 warnings"),
    ("Initcheck / Synccheck", "0 errors"),
])

doc.add_heading("8. Limitaciones que debes explicar", level=1)
bullet(doc, "La campaña CPU de 10 repeticiones para las cuatro escalas no terminó por costo de cálculo; la campaña CUDA completa sí terminó.")
bullet(doc, "La comparación con la línea histórica es orientativa porque cambian entorno, CUDA y protocolo.")
bullet(doc, "Los tiempos de fases CUDA del CSV son promedios acumulados; el log no conserva una muestra independiente de cada fase por repetición.")
bullet(doc, "Theta=1 no busca igualdad con fuerza directa: acepta más aproximación y por eso puede tener mayor error.")

doc.add_heading("9. Guion oral de 8–10 minutos", level=1)
for item in [
    "Problema: reducir el costo O(N²) de N cuerpos.",
    "Método: octree, centros de masa, theta y Leapfrog KDK.",
    "Implementación: CPU como referencia y CUDA con kernels y memoria persistente.",
    "Correcciones: validaciones finitas, benchmark estadístico y documentación reproducible.",
    "Resultados: mostrar la fila de 20.000 partículas y el speedup mediano.",
    "Calidad: 21 pruebas, validación CPU/GPU y cuatro sanitizers sin errores.",
    "Cierre: mencionar limitaciones y mostrar CSV/logs.",
]:
    numbered(doc, item)

doc.add_heading("10. Preguntas y respuestas", level=1)
qa = [
    ("¿Por qué Barnes-Hut mejora O(N²)?", "Agrupa partículas lejanas en nodos del octree y evita visitar cada partícula individual. El costo esperado se aproxima a O(N log N), según distribución y theta."),
    ("¿Qué significa theta?", "Es el umbral de apertura. Si el tamaño aparente del nodo es suficientemente pequeño, se usa su centro de masa; theta=0 desactiva la aproximación."),
    ("¿Por qué no se aproxima un nodo que contiene al objetivo?", "Podría incluir incorrectamente la propia masa de la partícula. Ese nodo se abre para conservar la autoexclusión."),
    ("¿Por qué se usa epsilon?", "Evita divisiones singulares cuando la distancia es cero o muy pequeña, especialmente con partículas coincidentes."),
    ("¿Por qué Leapfrog KDK?", "Es de segundo orden y simétrico en el tiempo: actualiza media velocidad, posición y segunda media velocidad."),
    ("¿Cómo comprobaron CPU contra GPU?", "Con los mismos datos, pasos y theta, comparando aceleraciones, posiciones y velocidades. En 20.000 partículas el error máximo reportado fue cero."),
    ("¿Cero error significa que siempre serán idénticos?", "No. Es el resultado de esa ejecución y precisión. Para generalizar se necesitan más distribuciones y tolerancias."),
    ("¿Qué confirmó Compute Sanitizer?", "Memcheck no detectó errores de memoria; Racecheck no detectó hazards; Initcheck y Synccheck terminaron sin errores."),
    ("¿Por qué ganó el bloque 64?", "En esa T4 y protocolo equilibró mejor ocupación, registros, divergencia y recorrido. No es universal."),
    ("¿Qué reportó PTXAS?", "18, 24 y 54 registros para los kernels de Leapfrog y Barnes-Hut; stack frame de 904 bytes y cero spills."),
    ("¿Por qué no reducir TAM_PILA?", "Debe cubrir el peor recorrido permitido; reducirla arbitrariamente podría causar desbordamiento y resultados inválidos."),
    ("¿Cuál es el cuello de botella?", "El kernel Barnes-Hut domina el tiempo CUDA. En 20k/bloque 128 el promedio fue aproximadamente 387,4 ms para Barnes-Hut."),
    ("¿Media o mediana?", "La media usa todas las muestras y es sensible a outliers; la mediana representa mejor una ejecución típica. Se reportan ambas y desviación muestral."),
    ("¿La comparación histórica demuestra mejora?", "No de forma controlada; cambia el entorno. Sirve como referencia, mientras la campaña nueva tiene su propio log y CSV."),
    ("¿Qué quedó pendiente?", "Una campaña CPU exhaustiva de 10 repeticiones en todas las escalas y una comparación histórica bajo condiciones idénticas; está documentado."),
    ("¿Qué pasa si theta aumenta?", "Se visita menos el árbol y baja el tiempo, pero aumenta el error de aproximación."),
    ("¿Por qué conservar CPU?", "Es referencia independiente, facilita depuración y permite validar sin depender de una GPU."),
    ("¿Cómo reproducir la campaña?", "Activar GPU en Colab, extraer el paquete, ejecutar pruebas/ejecutar_campana_colab.sh y conservar log y CSV."),
]
for question, answer in qa:
    p = doc.add_paragraph()
    p.add_run("Pregunta: " + question).bold = True
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.add_run("Respuesta: ").bold = True
    p.add_run(answer)

doc.add_heading("11. Evidencias que puedes mostrar", level=1)
for path in [
    "documentacion/INFORME_FINAL.md",
    "documentacion/auditoria/INFORME_AUDITORIA_COMPLETA.md",
    "documentacion/auditoria/MATRIZ_COMPONENTES.md",
    "documentacion/implementacion/REGISTRO_CAMBIOS.md",
    "documentacion/pruebas/INFORME_PRUEBAS.md",
    "resultados/auditoria/benchmarks/benchmark_resultados_estadisticos.csv",
    "resultados/auditoria/benchmarks/resultados_completos.csv",
    "resultados/auditoria/cuda/colab_campaign_20261211_051250.log",
    "resultados/auditoria/memoria/resumen_compute_sanitizer.md",
]:
    bullet(doc, path)

doc.add_heading("12. Cierre recomendado", level=1)
doc.add_paragraph("El proyecto no se evaluó solo por compilar: se revisaron arquitectura, algoritmos, memoria, integración CPU/GPU, pruebas y reproducibilidad. Las afirmaciones de rendimiento están respaldadas por CSV y logs; las limitaciones están documentadas y no se ocultaron.")

doc.save(OUT)
print(OUT)
