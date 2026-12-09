"""Molde de los cuadernos de arranque del proyecto final.

Cada mundo es un diccionario con sus textos y sus tres celdas de código propias: la carga
del dato, el primer vistazo y la partición con la línea base. Lo demás es común a todos.
"""
from molde import ARRANQUE


def celdas(m):
    trampas = "\n".join(f"- {t}" for t in m["trampas"])
    return [
("md", f'''
# Proyecto final · {m["titulo"]} (cuaderno de arranque)

**Taller en Ciencia de Datos y Aprendizaje Automático** · Especialización en Estadística · UNAL Manizales · 2026-II
Profesor: Carlos Manuel Orrego Franco

Este cuaderno es el punto de partida de tu proyecto final. {m.get("trae", "Trae el dato ya descargado y probado, un primer vistazo, la partición y la línea base.")} De ahí en adelante el proyecto es tuyo. El enunciado completo, con las fechas y la rúbrica, está en el PDF de este mundo, enlazado en el README del repositorio.

| Ficha | |
|---|---|
| **Objetivo pedagógico** | {m["objetivo"]} |
| **Enfoque** | {m["enfoque"]} |
| **Resultados de aprendizaje** | 1 (formular), 2 (preparar datos), 3 (flujo reproducible), 4 (implementar y evaluar), 5 (comunicar) y 6 (reflexión ética, técnica y operativa). |
| **Uso de IA** | Puedes pedirle a la IA todo el código que quieras. En la sustentación tendrás que cambiar una línea en vivo y explicar qué pasó, y señalar algo que la IA te entregó mal o dudoso. |
| **Entregable** | Repositorio que corre desde un clon limpio, este cuaderno completo, un tablero desplegado y la decisión en tres frases. |
'''),
("md", f'''
> **Antes de empezar: conoce la fuente.** {m["fuente"]} Explórala diez minutos y responde mirando la fuente:
>
> - ¿Quién publica el dato y para qué lo recogió?
> - ¿Qué es una fila?
> - ¿Qué licencia tiene y cómo se cita?
>
> **Mi respuesta:**
'''),
("code", ARRANQUE),
("md", f'''
## 1. Formulación

{m["encargo"]}

1. **Predecir.** {m["predecir"]}
2. **Explicar.** {m["explicar"]}
3. **Decidir.** {m["decidir"]}

### Las trampas de este mundo

{trampas}

### Lo que debes escribir antes de modelar

- ¿Quién decide con tu resultado y qué decide? **Mi respuesta:**
- ¿Cuál es tu métrica de éxito y por qué esa? **Mi respuesta:**
- ¿Qué acierto esperas de la línea base y del mejor modelo? **Mi apuesta:**
'''),
("md", '''
## 2. Datos

### 2.1 La descarga

Esta celda baja el dato de su fuente y lo deja congelado en `datos/cache/`, con su fecha y su huella MD5.
'''),
("code", m["carga"]),
("md", f'''
### 2.2 Primer vistazo

{m["vistazo_md"]}
'''),
("code", m["vistazo"]),
("md", '''
### 2.3 Tu limpieza y tu exploración

El primer vistazo no reemplaza la exploración. Decide qué filas y qué columnas entran, y deja escrito por qué.
'''),
("code", '''
# Tu limpieza y tu exploración. Cada decisión lleva un comentario con su razón.
'''),
("md", f'''
## 3. Modelado

### 3.1 La partición y la línea base

{m["base_md"]}
'''),
("code", m["base"]),
("md", '''
**Pregunta.** ¿Qué tendría que lograr un modelo para que valga la pena frente a esta línea base? **Mi respuesta:**

### 3.2 Predecir: al menos tres modelos

Compara al menos tres modelos con la misma partición y la misma métrica. Escoge con validación y mira la prueba una sola vez, al final.
'''),
("code", '''
# Tus modelos. Una tabla con la métrica de cada uno en validación, y la del elegido en prueba.
'''),
("md", '''
### 3.3 Explicar

Responde la segunda pregunta con evidencia: una gráfica o una tabla que cualquiera pueda leer.
'''),
("code", '''
# Tu explicación.
'''),
("md", '''
## 4. Comunicación

### 4.1 Decidir

Convierte el modelo en una regla que quien decide pueda aplicar, y muestra cuánto cuesta equivocarse en cada dirección.
'''),
("code", '''
# Tu regla de decisión y sus consecuencias.
'''),
("md", '''
### 4.2 La decisión en tres frases

1. **Qué recomiendo:**
2. **Por qué:**
3. **Qué tan seguro estoy y qué lo cambiaría:**

### 4.3 Riesgos y mantenimiento

- ¿A quién puede perjudicar un error de este modelo? **Mi respuesta:**
- ¿Qué habría que vigilar si esto se usara cada mes? **Mi respuesta:**
- ¿Qué te entregó mal la IA y cómo lo detectaste? **Mi respuesta:**

### 4.4 El tablero

El tablero vive en un archivo aparte de tu repositorio, `tablero.py`, y se despliega con Streamlit. Debe mostrar lo mismo que este cuaderno y dejar cambiar al menos una opción.
'''),
    ]


def del_enunciado(n):
    """Toma de herramientas/enunciados_final.py el encargo, las preguntas y las trampas del mundo n.

    Así el cuaderno y el PDF dicen lo mismo. Los textos del enunciado están en LaTeX y
    aquí se pasan a Markdown.
    """
    import re
    from enunciados_final import MUNDOS

    def markdown(texto):
        texto = re.sub(r"\\texttt\{(.*?)\}", lambda m: "`" + m.group(1).replace("\\_", "_") + "`", texto)
        texto = re.sub(r"\\textbf\{(.*?)\}", r"**\1**", texto)
        texto = re.sub(r"\\url\{(.*?)\}", r"\1", texto)
        return texto.replace("\\_", "_").replace("\\,", " ").replace("\\%", "%")

    mundo = next(m for m in MUNDOS if m["n"] == n)
    return {"encargo": markdown(mundo["encargo"]), "predecir": markdown(mundo["predecir"]),
            "explicar": markdown(mundo["explicar"]), "decidir": markdown(mundo["decidir"]),
            "trampas": [markdown(t) for t in mundo["trampas"]]}
