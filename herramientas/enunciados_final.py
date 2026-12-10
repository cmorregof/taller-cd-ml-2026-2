"""Genera el enunciado en LaTeX (y su PDF) de cada mundo del proyecto final.

    python herramientas/enunciados_final.py

Escribe `documentos/proyecto_final/Enunciado_NN_nombre.tex` y lo compila con pdflatex.
Los textos de cada mundo van en MUNDOS, ya en LaTeX. Las cifras de cada fuente son las
de la verificación de datos del curso (18 de noviembre de 2026).
"""
import subprocess
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DESTINO = RAIZ / "documentos" / "proyecto_final"

PREAMBULO = r"""\documentclass[11pt,letterpaper]{article}
% Plantilla: la del Syllabus del curso. Compilar con pdflatex.
\usepackage[spanish,es-nodecimaldot,es-noshorthands]{babel}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{geometry}
\usepackage{array}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{enumitem}
\usepackage{hyperref}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{setspace}
\geometry{letterpaper,left=2.2cm,right=2.2cm,top=1.7cm,bottom=1.8cm}
\setstretch{1.0}
\setlength{\parskip}{0.4em}
\setlength{\parindent}{0pt}
\hypersetup{colorlinks=true,linkcolor=black,urlcolor=blue,citecolor=black}
\titleformat{\section}{\normalfont\large\bfseries}{\thesection.}{0.5em}{}
\titlespacing*{\section}{0pt}{0.9em}{0.2em}
\renewcommand{\arraystretch}{1.2}
\setlist{itemsep=0.15em,topsep=0.2em}
\pagestyle{plain}
\begin{document}
"""

CUERPO = r"""\begin{center}
    {\large \textbf{Universidad Nacional de Colombia, Sede Manizales}}\\
    {\normalsize Departamento de Matemáticas y Estadística}\\[0.5em]
    {\normalsize Taller en Ciencia de Datos y Aprendizaje Automático · 2026-II}\\[0.6em]
    {\Large \textbf{Proyecto final}}\\[0.3em]
    {\LARGE \textbf{@TITULO@}}\\[0.2em]
    {\normalsize @TIPO@}
\end{center}

\begin{tabularx}{\textwidth}{>{\bfseries}p{2.3cm}X>{\bfseries}p{1.9cm}p{5.6cm}}
Estudiante: & \hrulefill & Profesor: & Carlos Manuel Orrego Franco\\
\end{tabularx}

\section{El encargo}
@ENCARGO@

El proyecto consiste en llevar este mundo de datos a producto. Es individual y vale el 40\,\% de la nota del curso.

\section{Los datos}
\begin{tabularx}{\textwidth}{>{\bfseries}p{3.2cm}X}
Fuente: & @FUENTE@\\
Qué es una fila: & @FILA@\\
Tamaño: & @TAMANO@\\
Licencia: & @LICENCIA@\\
Cómo se bajan: & Con el cuaderno de arranque \texttt{proyectos/final/@CUADERNO@.ipynb} del repositorio del curso, \url{https://github.com/cmorregof/taller-cd-ml-2026-2}. El README tiene el botón para abrirlo en Colab. La primera celda de datos es \texttt{@DESCARGA@}.\\
\end{tabularx}

\section{Las tres preguntas}
\begin{enumerate}[label=\arabic*.]
    \item \textbf{Predecir.} @PREDECIR@
    \item \textbf{Explicar.} @EXPLICAR@
    \item \textbf{Decidir.} @DECIDIR@
\end{enumerate}

\section{Las trampas de este mundo}
Estas son las condiciones que salieron al verificar los datos. Un proyecto que las ignore llega a resultados que no se sostienen.
\begin{itemize}
@TRAMPAS@
\end{itemize}

\section{Lo que entregas}
Todo queda en tu repositorio de GitHub. Cada entrega se hace en su tarea de Classroom, con el enlace del repositorio.
\begin{enumerate}[label=\arabic*.]
    \item \textbf{Repositorio.} Corre desde un clon limpio, trae el script que congela los datos y un README de una página escrito como memo para quien decide.
    \item \textbf{Cuaderno.} Tiene las cuatro secciones del curso (formulación, datos, modelado y comunicación) y las salidas guardadas. En el modelado hay una línea base y al menos tres modelos comparados con una partición honesta.
    \item \textbf{Pieza desplegada.} Un tablero en Streamlit con enlace público, donde quien decide pueda cambiar al menos una opción y ver el resultado. Hay una plantilla en \texttt{proyectos/final/plantilla\_tablero} del repositorio del curso.
    \item \textbf{Cierre.} La decisión en tres frases, las diapositivas y el borrador de un post de LinkedIn con una gráfica propia.
\end{enumerate}

\begin{tabularx}{\textwidth}{>{\bfseries}p{4.6cm}X}
\toprule
Fecha & Qué pasa\\
\midrule
Sábado 12 de diciembre & Armado en clase. Al cierre, \textbf{primera entrega}: el repositorio corre desde un clon limpio y el cuaderno tiene completas la formulación, los datos y la línea base. Vale la cuarta parte de la nota del proyecto.\\
Martes 15 de diciembre & \textbf{Segunda entrega} y sustentación frente a todo el grupo, con diapositivas y tu tablero en Streamlit en vivo: 12 minutos de exposición y 8 de preguntas. El repositorio se congela al empezar la sesión.\\
\bottomrule
\end{tabularx}

\section{Cómo se califica}
La sustentación se califica sobre 100 puntos.

\begin{tabularx}{\textwidth}{>{\bfseries}p{4.7cm}cX}
\toprule
Criterio & Puntos & Puntaje completo cuando\\
\midrule
Formulación y decisión & 15 & El problema tiene a alguien que decide y una métrica de éxito. La decisión en tres frases se sigue de los resultados.\\
Datos & 15 & El repositorio corre desde un clon limpio, los datos están congelados con script y la limpieza se justifica.\\
Modelado y validación & 20 & Hay línea base, al menos tres modelos y una partición sin fuga. Dices con franqueza cuánto le gana el modelo a la línea base.\\
Pieza desplegada & 15 & El enlace funciona durante la sustentación y lo que muestra coincide con el cuaderno.\\
Defensa del código & 25 & Cambias una línea en vivo, predices el efecto y explicas el resultado. Señalas un error o una duda real de la IA.\\
Comunicación & 10 & Respetas los 12 minutos y las gráficas se leen solas.\\
\bottomrule
\end{tabularx}

\textbf{Uso de IA.} Puedes pedirle a la IA todo el código que quieras. Se califica que sepas explicar cada decisión y auditar lo que la IA te entregó. Un repositorio que no corre desde un clon limpio no se sustenta.
\end{document}
"""

MUNDOS = [
    dict(n=1, archivo="el_precio_del_cafe", titulo="El precio del café", tipo="Serie de tiempo",
         encargo=r"Una caficultora de Chinchiná tiene la cosecha lista y puede venderla hoy en la cooperativa o guardarla unos días. Cada día de espera cuesta bodega y riesgo. Quiere saber si vale la pena esperar y cuánto puede perder si se equivoca.",
         fuente=r"Federación Nacional de Cafeteros, archivo de Excel «Precios, área y producción de café» (\url{https://federaciondecafeteros.org/wp/estadisticas-cafeteras/}).",
         fila=r"Un día, con el precio interno de referencia en pesos por carga de 125 kg de café pergamino seco.",
         tamano=r"Serie diaria desde el 2 de enero de 2003, en la hoja «1. Precio Interno Diario».",
         licencia=r"Datos públicos de la Federación. Se cita la fuente.",
         descarga=r'descargar("cafe")',
         predecir=r"¿Cuánto valdrá la carga la próxima semana?",
         explicar=r"¿Cuánto lo mueve el dólar y cuánto el precio externo del café?",
         decidir=r"Con la cosecha lista, ¿vende hoy o espera?",
         trampas=[r"El precio interno sigue de cerca al precio externo convertido a pesos: sus cambios mensuales tienen una correlación de 0,92. No es una variable que se mueva sola, y eso cambia lo que significa explicarla.",
                  r"El precio externo que trae el Excel es mensual y es un precio ex dock, no la cotización de Nueva York. Los de Nueva York están en otra hoja, desde 2000. Decide cómo los cruzas con el precio diario.",
                  r"El dólar no viene en el archivo. El cuaderno de arranque descarga también la TRM.",
                  r"La serie trae todos los días del calendario, también los domingos, y en uno de cada tres días el precio repite el del día anterior. Una semana no son siete cambios de precio.",
                  r"La Federación cambia la dirección del archivo cada mes. Conviene congelar el dato el primer día."]),
    dict(n=2, archivo="el_dolar", titulo="El dólar", tipo="Serie de tiempo",
         encargo=r"Una empresa de Manizales importa maquinaria y debe pagar una factura en dólares dentro de tres meses. La gerente financiera quiere saber si cubre el pago hoy o si espera, y quiere la respuesta con números.",
         fuente=r"Tasa Representativa del Mercado, portal de datos abiertos del Estado, conjunto \texttt{32sa-8pi3} (\url{https://www.datos.gov.co/d/32sa-8pi3}).",
         fila=r"Un intervalo de vigencia de la tasa, con su fecha de inicio, su fecha final y el valor en pesos.",
         tamano=r"Serie desde el 2 de diciembre de 1991.",
         licencia=r"CC BY-SA 4.0.",
         descarga=r'descargar("trm")',
         predecir=r"¿Cuánto valdrá el dólar mañana, y dentro de tres meses?",
         explicar=r"¿Por qué casi ningún modelo le gana a «mañana igual que hoy»?",
         decidir=r"¿La importadora cubre ya el pago, o espera?",
         trampas=[r"Cada fila es un intervalo de vigencia y no un día. Los fines de semana y los festivos comparten una sola fila. Para trabajar con fechas del calendario hay que expandir la serie a días. Para pronosticar a un día conviene ir de una publicación a la siguiente.",
                  r"La consulta al portal entrega mil filas si no se le pone límite. El cuaderno de arranque ya lo resuelve.",
                  r"Los datos no traen el costo de la cobertura. Hay que suponerlo, decir de dónde sale el supuesto y mostrar cómo cambia la decisión si el supuesto cambia."]),
    dict(n=3, archivo="nacer_en_colombia", titulo="Nacer en Colombia", tipo="Registros administrativos",
         encargo=r"La Secretaría de Salud de un departamento quiere reforzar el control prenatal y solo tiene presupuesto para unos pocos municipios. Necesita saber dónde nacen más niños con bajo peso y qué tienen en común esos nacimientos.",
         fuente=r"Estadísticas Vitales del DANE, microdatos de nacimientos, catálogos 876 (año 2023) y 878 (año 2024) de \url{https://microdatos.dane.gov.co}.",
         fila=r"Un nacimiento, con datos de la madre, del parto y del recién nacido.",
         tamano=r"515.549 nacimientos en 2023 y 453.901 en 2024.",
         licencia=r"Uso con cita al DANE. El DANE no permite republicar los archivos.",
         descarga=r'descargar("nacimientos", anio=2023)',
         predecir=r"¿Qué nacimientos serán de bajo peso?",
         explicar=r"¿Qué factores del registro pesan más?",
         decidir=r"¿En qué municipios refuerzas el control prenatal?",
         trampas=[r"El peso viene en rangos y no en gramos. Bajo peso son los códigos 1 a 4.",
                  r"El tiempo de gestación, la talla y el APGAR se conocen al nacer, igual que el peso. Si entran al modelo, este adivina la respuesta con información que no existía durante el embarazo. Hay que excluirlos.",
                  r"Los archivos no se pueden republicar. Tu repositorio lleva el script de descarga y no los datos."]),
    dict(n=4, archivo="exoplanetas", titulo="Exoplanetas", tipo="Tabla astronómica",
         encargo=r"Un observatorio tiene veinte noches de telescopio para confirmar candidatos a planeta detectados por la misión Kepler. Cada noche gastada en un falso positivo es una noche perdida. El comité que asigna el tiempo quiere una lista ordenada y una razón para cada puesto.",
         fuente=r"NASA Exoplanet Archive, tabla \texttt{cumulative} de objetos de interés de Kepler, consultada por TAP (\url{https://exoplanetarchive.ipac.caltech.edu}).",
         fila=r"Un objeto de interés de Kepler, con las medidas de su señal de tránsito y su disposición: confirmado, candidato o falso positivo.",
         tamano=r"9.564 filas.",
         licencia=r"Datos públicos de la NASA. Se citan el archivo y la misión.",
         descarga=r'descargar("kepler")',
         predecir=r"¿Planeta o impostor?",
         explicar=r"¿Qué rasgos de la señal delatan al falso positivo?",
         decidir=r"Con veinte noches de telescopio, ¿qué candidatos confirmas?",
         trampas=[r"Varias columnas ya contienen la respuesta: \texttt{koi\_score}, las \texttt{koi\_fpflag\_*}, \texttt{koi\_pdisposition}, \texttt{koi\_comment} y \texttt{kepler\_name}. Hay que excluirlas.",
                  r"El número del objeto, \texttt{kepoi\_name}, y las columnas de procedencia del catálogo tampoco son señal. Separan las clases por el orden en que se descubrieron y se revisaron los objetos, no por lo que se midió.",
                  r"Los objetos marcados como candidatos no tienen respuesta todavía. Sirven para la decisión, no para medir el acierto."]),
    dict(n=5, archivo="radiografias", titulo="Radiografías", tipo="Imágenes médicas",
         encargo=r"Un hospital pediátrico quiere una ayuda para ordenar la lectura de placas de tórax cuando el servicio de urgencias está lleno. La directora médica quiere saber si un modelo sirve para eso y qué tendría que pasar antes de usarlo en otro lugar.",
         fuente=r"Kermany y colaboradores, radiografías de tórax pediátricas, Mendeley Data, conjunto rscbjbr9sj, versión 2 (\url{https://data.mendeley.com/datasets/rscbjbr9sj/2}).",
         fila=r"Una placa de tórax de un niño, marcada como normal o con neumonía.",
         tamano=r"5.856 imágenes.",
         licencia=r"CC BY 4.0.",
         descarga=r'descargar("radiografias")',
         predecir=r"¿Neumonía o normal?",
         explicar=r"¿El modelo mira el pulmón o las marcas de la placa?",
         decidir=r"¿Lo pondrías a ordenar la lectura de placas en ese hospital? ¿Qué evidencia te faltaría para llevarlo a adultos en Manizales?",
         trampas=[r"El conjunto trae solo dos carpetas, entrenamiento y prueba. La validación hay que armarla.",
                  r"Hay varias placas por paciente, y el identificador que trae el nombre de cada archivo no deja claro si numera aparte las placas de bacteria y las de virus. Con la lectura prudente, 170 pacientes estarían en entrenamiento y en prueba. El cuaderno de arranque saca sus placas del entrenamiento y te pide decidir si esa lectura es la correcta.",
                  r"Todas las placas son de niños de un solo hospital. Los datos no dicen nada sobre adultos ni sobre otros equipos de rayos X.",
                  r"El cuaderno de arranque entrega ya hecha la extracción de variables con una red preentrenada, para que el esfuerzo se vaya en el problema y no en la plomería."]),
    dict(n=6, archivo="noticias_falsas", titulo="Noticias falsas", tipo="Texto",
         encargo=r"Un medio regional recibe cada día decenas de noticias que circulan en redes. La jefa de verificación tiene dos personas y quiere una regla para decidir qué se bloquea, qué se etiqueta y qué se le manda a un verificador.",
         fuente=r"Spanish Fake News Corpus, Posadas-Durán y colaboradores (\url{https://github.com/jpposadas/FakeNewsCorpusSpanish}).",
         fila=r"Una noticia en español, con titular, texto, tema, medio, enlace y su etiqueta: verdadera o falsa.",
         tamano=r"1.543 noticias en tres archivos: 676 de entrenamiento, 295 de desarrollo y 572 de prueba.",
         licencia=r"CC BY 4.0.",
         descarga=r'descargar("noticias\_falsas")',
         predecir=r"¿Verdadera o falsa?",
         explicar=r"¿El modelo aprende el estilo o aprende el tema?",
         decidir=r"¿Bloqueas, etiquetas o mandas a un verificador?",
         trampas=[r"El medio y el enlace delatan la respuesta, porque hay medios que solo publican noticias falsas. Hay que excluir las columnas \texttt{source} y \texttt{link}.",
                  r"El espejo del corpus en Hugging Face trae solo 572 noticias. Se usa el repositorio original.",
                  r"El archivo de prueba trae temas que no aparecen en el de entrenamiento. Conviene medir el acierto por tema antes de creerle al promedio."]),
    dict(n=7, archivo="soplos", titulo="Soplos", tipo="Audio médico",
         encargo=r"Una campaña de tamizaje escolar va a auscultar a cientos de niños con un estetoscopio digital. No hay cardiólogo en el sitio. La coordinadora quiere saber a qué niños remitir y cuántas remisiones innecesarias está aceptando.",
         fuente=r"CirCor DigiScope Phonocardiogram Dataset, versión 1.0.3, PhysioNet (\url{https://physionet.org/content/circor-heart-sound/1.0.3/}).",
         fila=r"Un paciente, con sus grabaciones de estetoscopio en varios puntos del pecho y la anotación de si tiene soplo.",
         tamano=r"942 pacientes y 3.163 grabaciones, 449,5 MB.",
         licencia=r"La que declara PhysioNet en la página del conjunto. Se citan los autores.",
         descarga=r'descargar("soplos")',
         predecir=r"¿Hay soplo o no?",
         explicar=r"¿En qué punto del pecho se detecta mejor?",
         decidir=r"En un tamizaje escolar, ¿a quién remites?",
         trampas=[r"Cada paciente tiene varias grabaciones. La partición se hace por paciente. Además, 70 niños fueron a dos campañas y tienen dos identificadores. El cuaderno de arranque los junta para que ninguno quede a los dos lados de la partición.",
                  r"Las columnas que describen la ubicación y las características del soplo solo se llenan cuando hay soplo. Si entran al modelo, este ya conoce la respuesta.",
                  r"Es el mundo más exigente de los diez. El cuaderno de arranque entrega ya hecha la extracción de variables del audio.",
                  r"Los datos son de niños y están anonimizados. Se tratan con el cuidado que eso pide."]),
    dict(n=8, archivo="variantes", titulo="Variantes", tipo="Vigilancia genómica",
         encargo=r"El equipo de vigilancia de un instituto de salud sigue las variantes del SARS-CoV-2 con las secuencias que cada país publica. La directora quiere saber cuándo dar la alerta por una variante nueva y cuánto se puede confiar en los conteos.",
         fuente=r"Nextstrain, conteos de secuencias por país, día y clado del proyecto \texttt{forecasts-ncov} (\url{https://github.com/nextstrain/forecasts-ncov}).",
         fila=r"Un país, un día y un clado, con el número de secuencias reportadas.",
         tamano=r"Depende del periodo y de los países que escojas. Fíjalo en la formulación.",
         licencia=r"La que declara Nextstrain para sus datos abiertos. Se cita a Nextstrain y a los laboratorios de origen.",
         descarga=r'descargar("variantes")',
         predecir=r"¿Cuál será la variante dominante del mes siguiente?",
         explicar=r"¿Cuánto del conteo refleja contagio y cuánto refleja quién secuencia?",
         decidir=r"¿Cuándo das la alerta?",
         trampas=[r"Las muestras pequeñas de metadatos que publica Nextstrain están equilibradas a propósito y no sirven para medir prevalencia. Por eso se usan los conteos por país, día y clado.",
                  r"Un país que secuencia mucho pesa más en los conteos que uno que secuencia poco. Se trabaja con proporciones dentro de cada país.",
                  r"Los conteos de las últimas semanas siempre están incompletos, porque las secuencias llegan con retraso."]),
    dict(n=9, archivo="ajedrez", titulo="Ajedrez", tipo="Secuencias",
         encargo=r"Una plataforma de ajedrez en línea quiere que sus partidas sean parejas, porque los jugadores se van cuando pierden o ganan siempre. El equipo de producto quiere una regla de emparejamiento y quiere saber cuánto del resultado se decide antes de la primera jugada.",
         fuente=r"Base de datos abierta de Lichess, partidas clasificadas de enero de 2013 (\url{https://database.lichess.org}).",
         fila=r"Una partida, con el Elo de cada jugador, la apertura, el control de tiempo, las jugadas y el resultado.",
         tamano=r"121.332 partidas, todas las clasificadas de ese mes.",
         licencia=r"CC0.",
         descarga=r'descargar("ajedrez")',
         predecir=r"¿Quién gana, a partir del Elo de los jugadores y del control de tiempo? ¿Cuánto mejora la predicción cuando ya se conoce la apertura?",
         explicar=r"¿Cuánto pesa el control de tiempo frente a la diferencia de Elo?",
         decidir=r"¿A quién emparejas para que la partida sea pareja?",
         trampas=[r"El reloj jugada por jugada solo existe en los archivos desde abril de 2017. Con enero de 2013 se estudia el control de tiempo de la partida, no el tiempo gastado en cada jugada.",
                  r"Un mismo jugador aparece en muchas partidas. Si sus partidas quedan en entrenamiento y en prueba, el modelo puede estar reconociendo jugadores.",
                  r"El cambio de Elo que trae cada partida se calcula con el resultado. No puede entrar al modelo.",
                  r"El número de jugadas y la forma en que terminó la partida se conocen solo al final. Tampoco pueden entrar."]),
    dict(n=10, archivo="sismos", titulo="Sismos", tipo="Eventos en el espacio y el tiempo",
         encargo=r"La oficina de gestión del riesgo de una ciudad del Eje Cafetero prepara su plan para los próximos años. Quiere saber cuántos sismos debe esperar y con qué probabilidad llegará uno fuerte, y quiere entender por qué nadie le puede dar una fecha.",
         fuente=r"Catálogo del Servicio Geológico de los Estados Unidos, servicio FDSN (\url{https://earthquake.usgs.gov/fdsnws/event/1/}).",
         fila=r"Un sismo, con fecha, hora, latitud, longitud, profundidad y magnitud.",
         tamano=r"Depende de la región y del periodo que definas. Fíjalos en la formulación.",
         licencia=r"Datos públicos del USGS. Se cita el catálogo.",
         descarga=r'descargar("sismos")',
         predecir=r"¿Cuántos sismos de magnitud 4 o más habrá el año entrante en el Eje Cafetero?",
         explicar=r"¿Por qué se puede estimar cuántos y no cuándo?",
         decidir=r"¿Qué probabilidad hay de al menos un sismo de magnitud 6 o más en los próximos treinta años, y qué le recomiendas a la oficina con esa cifra?",
         trampas=[r"La región se define con una caja de coordenadas, y la respuesta cambia con la caja. Hay que justificarla y mostrar qué pasa si se agranda.",
                  r"El catálogo no registra igual de bien los sismos pequeños en todas las épocas. Hay que escoger una magnitud mínima desde la cual el catálogo esté completo.",
                  r"El catálogo no trae edificios ni daños. La decisión se apoya en frecuencias y probabilidades.",
                  r"Después de un sismo fuerte vienen réplicas, y eso rompe el supuesto de que los sismos llegan de forma independiente. Hay que decir qué se hace con ellas.",
                  r"Se usa el catálogo del USGS porque el del Servicio Geológico Colombiano no se pudo descargar al verificar los datos."]),
]


def escribir(mundo):
    trampas = "\n".join(f"    \\item {t}" for t in mundo["trampas"])
    texto = CUERPO
    for clave, valor in {"TITULO": mundo["titulo"], "TIPO": mundo["tipo"], "ENCARGO": mundo["encargo"],
                         "FUENTE": mundo["fuente"], "FILA": mundo["fila"], "TAMANO": mundo["tamano"],
                         "LICENCIA": mundo["licencia"], "DESCARGA": mundo["descarga"],
                         "CUADERNO": f"p{mundo['n']:02d}\\_{mundo['archivo']}".replace("_", "\\_").replace("\\\\_", "\\_"),
                         "PREDECIR": mundo["predecir"], "EXPLICAR": mundo["explicar"],
                         "DECIDIR": mundo["decidir"], "TRAMPAS": trampas}.items():
        texto = texto.replace(f"@{clave}@", valor)
    nombre = f"Enunciado_{mundo['n']:02d}_{mundo['archivo']}"
    DESTINO.mkdir(parents=True, exist_ok=True)
    (DESTINO / f"{nombre}.tex").write_text(PREAMBULO + texto, encoding="utf-8")
    for _ in range(2):
        salida = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{nombre}.tex"],
                                cwd=DESTINO, capture_output=True, text=True, errors="replace")
        if salida.returncode != 0:
            raise RuntimeError(f"{nombre}: {salida.stdout[-1500:]}")
    for extension in (".aux", ".log", ".out"):
        (DESTINO / f"{nombre}{extension}").unlink(missing_ok=True)
    print("OK", nombre)


if __name__ == "__main__":
    for mundo in MUNDOS:
        escribir(mundo)
