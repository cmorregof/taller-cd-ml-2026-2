"""Datos de los mundos del proyecto final (los que estaban reservados para la nota intermedia)."""
from __future__ import annotations

import io
import time

import pandas as pd
import requests

AGENTE = {"User-Agent": "taller-cd-ml-2026-2"}


def _pedir(url: str, intentos: int = 4, **opciones) -> requests.Response:
    ultimo = None
    opciones.setdefault("timeout", 300)
    encabezados = {**AGENTE, **opciones.pop("headers", {})}
    for intento in range(intentos):
        try:
            respuesta = requests.get(url, headers=encabezados, **opciones)
            respuesta.raise_for_status()
            return respuesta
        except Exception as error:
            ultimo = error
            time.sleep(3 * (intento + 1))
    raise RuntimeError(f"La fuente no respondió: {url[:120]}") from ultimo


# ------------------------------------------------------------ Noticias falsas
NOTICIAS = "https://raw.githubusercontent.com/jpposadas/FakeNewsCorpusSpanish/master/"
NOTICIAS_ARCHIVOS = {"entrenamiento": "train.xlsx", "desarrollo": "development.xlsx", "prueba": "test.xlsx"}


def construir_noticias_falsas() -> pd.DataFrame:
    """Las 1.543 noticias del Spanish Fake News Corpus, en sus tres archivos originales.

    Los tres archivos traen las mismas siete columnas, pero el de prueba las escribe en
    mayúsculas y llama TOPICS al tema. Aquí quedan con un solo nombre, en minúsculas. La
    columna `particion` dice de qué archivo salió cada noticia. Los textos no se tocan:
    el corpus ya trae los números reemplazados por *NUMBER* y las direcciones por *URL*.
    """
    partes = []
    for particion, archivo in NOTICIAS_ARCHIVOS.items():
        tabla = pd.read_excel(io.BytesIO(_pedir(NOTICIAS + archivo).content))
        tabla.columns = [c.lower() for c in tabla.columns]
        tabla = tabla.rename(columns={"topics": "topic"})
        esperadas = ["id", "category", "topic", "source", "headline", "text", "link"]
        if list(tabla.columns) != esperadas:
            raise ValueError(f"El corpus cambió de columnas en {archivo}: {list(tabla.columns)}")
        partes.append(tabla.assign(particion=particion))
    completo = pd.concat(partes, ignore_index=True)
    return completo[["particion", "id", "category", "topic", "source", "headline", "text", "link"]]


def _comprobar(tabla: pd.DataFrame, esperadas, nombre: str) -> None:
    """Detiene todo con un mensaje claro si la fuente cambió de columnas."""
    faltan = [c for c in esperadas if c not in tabla.columns]
    if faltan:
        raise ValueError(f"La fuente de «{nombre}» cambió: faltan las columnas {faltan}. "
                         f"Columnas que llegaron: {list(tabla.columns)[:30]}. Avísale al profesor.")


# ------------------------------------------------------------------ El dólar
TRM = "https://www.datos.gov.co/resource/32sa-8pi3.csv"


def construir_trm() -> pd.DataFrame:
    """La TRM tal como la publica el portal de datos abiertos: un intervalo de vigencia por fila.

    El portal entrega mil filas si no se le pide otra cosa. Aquí se le pide un límite de
    cincuenta mil, que sobra para la serie completa, y se ordena por fecha de inicio. Cada
    fila trae el valor, la unidad y las fechas de inicio y fin de su vigencia. No se
    expande a días: eso se hace a la vista en el cuaderno.
    """
    respuesta = _pedir(TRM, params={"$limit": 50000, "$order": "vigenciadesde ASC"}, timeout=120)
    tabla = pd.read_csv(io.StringIO(respuesta.text))
    _comprobar(tabla, ["valor", "unidad", "vigenciadesde", "vigenciahasta"], "trm")
    if len(tabla) >= 50000 or len(tabla) < 8000:
        raise ValueError(f"La TRM llegó con {len(tabla)} filas. Revisa el límite de la consulta.")
    for columna in ["vigenciadesde", "vigenciahasta"]:
        tabla[columna] = pd.to_datetime(tabla[columna]).dt.strftime("%Y-%m-%d")
    return tabla[["vigenciadesde", "vigenciahasta", "valor", "unidad"]].reset_index(drop=True)


# ---------------------------------------------------------------- Exoplanetas
KEPLER = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


def construir_kepler() -> pd.DataFrame:
    """La tabla `cumulative` de objetos de interés de Kepler (KOI), completa, del NASA Exoplanet Archive.

    Se pide por TAP, el protocolo de consultas del archivo, con todas sus columnas.
    """
    consulta = "select * from cumulative order by kepoi_name"
    respuesta = _pedir(KEPLER, params={"query": consulta, "format": "csv"}, timeout=300)
    tabla = pd.read_csv(io.StringIO(respuesta.text), low_memory=False)
    _comprobar(tabla, ["kepid", "kepoi_name", "kepler_name", "koi_disposition", "koi_pdisposition",
                       "koi_score", "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
                       "koi_period", "koi_depth", "koi_duration", "koi_prad", "koi_model_snr",
                       "koi_steff", "koi_srad", "koi_kepmag"], "kepler")
    return tabla


# --------------------------------------------------------------------- Soplos
CIRCOR = "https://physionet-open.s3.amazonaws.com/circor-heart-sound/1.0.3/"


def construir_soplos() -> pd.DataFrame:
    """CirCor DigiScope 1.0.3: la tabla de los 942 pacientes y sus 3.163 grabaciones.

    La tabla es `training_data.csv` tal como la publica PhysioNet, con una columna más,
    `grabaciones`, que lista los archivos de audio de cada paciente según el índice
    RECORDS del conjunto. Los .wav (4.000 muestras por segundo, 449,5 MB en total) quedan
    sin tocar en `datos/cache/soplos/`. Se usa el depósito público de PhysioNet en
    Amazon, el mismo de la clase 8.
    """
    from .clase05_imagenes import CACHE, en_paralelo

    tabla = pd.read_csv(io.BytesIO(_pedir(CIRCOR + "training_data.csv", timeout=120).content))
    _comprobar(tabla, ["Patient ID", "Recording locations:", "Age", "Sex", "Height", "Weight",
                       "Pregnancy status", "Murmur", "Murmur locations", "Most audible location",
                       "Systolic murmur timing", "Outcome", "Campaign", "Additional ID"], "soplos")
    registros = [r.split("/")[-1] for r in _pedir(CIRCOR + "RECORDS", timeout=120).text.split()]
    por_paciente = {}
    for r in registros:
        por_paciente.setdefault(int(r.split("_")[0]), []).append(r)
    tabla["grabaciones"] = tabla["Patient ID"].map(lambda p: "+".join(por_paciente.get(p, [])))
    if (tabla["grabaciones"] == "").any() or len(registros) != 3163:
        print(f"   Aviso: {len(registros)} grabaciones en RECORDS; pacientes sin grabación: "
              f"{(tabla['grabaciones'] == '').sum()}.")
    carpeta = CACHE / "soplos"
    carpeta.mkdir(parents=True, exist_ok=True)

    def bajar(nombre):
        contenido = _pedir(CIRCOR + f"training_data/{nombre}.wav", timeout=120).content
        if contenido[:4] != b"RIFF":
            raise ValueError(f"{nombre}.wav no es un WAV")
        (carpeta / f"{nombre}.wav").write_bytes(contenido)

    pendientes = [r for r in registros if not (carpeta / f"{r}.wav").exists()]
    en_paralelo(bajar, pendientes, hilos=16, aviso="grabaciones", cada=500)
    return tabla


# ------------------------------------------------------------------ Variantes
VARIANTES = "https://data.nextstrain.org/files/workflows/forecasts-ncov/open/nextstrain_clades/global.tsv.gz"


def construir_variantes() -> pd.DataFrame:
    """Conteos de secuencias de SARS-CoV-2 por país, día y clado de Nextstrain, datos abiertos (GenBank).

    Es el archivo que prepara el proyecto forecasts-ncov de Nextstrain para sus modelos.
    Se usa la versión abierta (GenBank) y no la de GISAID, que no permite redistribuir.
    Nextstrain lo regenera a diario, así que el MD5 cambia de un día a otro.
    """
    tabla = pd.read_csv(io.BytesIO(_pedir(VARIANTES, timeout=300).content), sep="\t", compression="gzip")
    _comprobar(tabla, ["location", "clade", "date", "sequences"], "variantes")
    return tabla.sort_values(["location", "date", "clade"]).reset_index(drop=True)


FICHAS = {
    "noticias_falsas": {
        "titulo": "Spanish Fake News Corpus: 1.543 noticias en español, verdaderas y falsas",
        "fuente": "Posadas-Durán y colaboradores, Spanish Fake News Corpus, GitHub jpposadas/FakeNewsCorpusSpanish",
        "url": "https://github.com/jpposadas/FakeNewsCorpusSpanish",
        "licencia": "CC BY 4.0. Citar a los autores del corpus.",
        "constructor": construir_noticias_falsas,
        "md5": None,
    },
    "trm": {
        "titulo": "Tasa Representativa del Mercado (TRM): un intervalo de vigencia por fila, desde 1991",
        "fuente": "Superintendencia Financiera de Colombia, portal datos.gov.co, conjunto 32sa-8pi3",
        "url": "https://www.datos.gov.co/d/32sa-8pi3",
        "licencia": "CC BY-SA 4.0. Citar a la Superintendencia Financiera y al portal de datos abiertos.",
        "constructor": construir_trm,
        "md5": None,    # la serie crece cada día hábil
    },
    "kepler": {
        "titulo": "Kepler: tabla cumulative de los 9.564 objetos de interés (KOI)",
        "fuente": "NASA Exoplanet Archive, tabla cumulative, consulta TAP",
        "url": "https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html",
        "licencia": "Datos públicos de la NASA. Citar al NASA Exoplanet Archive y a la misión Kepler.",
        "constructor": construir_kepler,
        "md5": None,
    },
    "soplos": {
        "titulo": "CirCor DigiScope 1.0.3: 942 pacientes y 3.163 grabaciones de fonocardiograma",
        "fuente": "Oliveira y otros (2022), PhysioNet, CirCor DigiScope Phonocardiogram Dataset 1.0.3",
        "url": "https://physionet.org/content/circor-heart-sound/1.0.3/",
        "documentacion": "https://doi.org/10.1109/JBHI.2021.3137048",
        "licencia": "Open Data Commons Attribution (ODC-By) 1.0. Citar a los autores y a PhysioNet.",
        "constructor": construir_soplos,
        "md5": None,
    },
    "variantes": {
        "titulo": "Nextstrain: secuencias de SARS-CoV-2 por país, día y clado (datos abiertos de GenBank)",
        "fuente": "Nextstrain, proyecto forecasts-ncov, open/nextstrain_clades/global.tsv.gz",
        "url": "https://github.com/nextstrain/forecasts-ncov/blob/main/ingest/README.md",
        "licencia": "Datos abiertos de Nextstrain (GenBank). Citar a Nextstrain y a los laboratorios que publicaron las secuencias.",
        "constructor": construir_variantes,
        "md5": None,    # Nextstrain lo regenera a diario
    },
}
