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


# ---------------------------------------------------------- El precio del café
CAFE_PAGINA = "https://federaciondecafeteros.org/wp/estadisticas-cafeteras/"
CAFE_HOJA_DIARIA = "1. Precio Interno Diario"
CAFE_HOJA_EXTERNA = "3. Precio Ex_Dock Mensual"


def _cafe_excel() -> tuple[bytes, str]:
    """Busca en la página de estadísticas el enlace vigente del Excel de precios y lo baja.

    La Federación cambia la dirección del archivo cada mes (el nombre lleva el mes), así
    que el enlace no se puede dejar fijo: se lee de la página.
    """
    import re

    pagina = _pedir(CAFE_PAGINA, timeout=120).text
    enlaces = sorted(set(re.findall(r'https?://[^"\'\s>]*Precios-area-y-produccion[^"\'\s>]*\.xlsx', pagina)))
    if not enlaces:
        raise ValueError(f"No encontré el enlace al Excel «Precios, área y producción de café» en {CAFE_PAGINA}. "
                         "La Federación pudo haber cambiado la página. Avísale al profesor.")
    if len(enlaces) > 1:
        print(f"   La página trae {len(enlaces)} enlaces de precios; uso el primero: {enlaces[0]}")
    print(f"   Excel vigente: {enlaces[0]}", flush=True)
    return _pedir(enlaces[0], timeout=300).content, enlaces[0]


def _cafe_hoja(contenido: bytes, hoja: str, columnas: list[str]) -> pd.DataFrame:
    """Lee una hoja del Excel de la Federación: los títulos ocupan las primeras filas y la tabla empieza después."""
    libro = pd.ExcelFile(io.BytesIO(contenido))
    if hoja not in libro.sheet_names:
        raise ValueError(f"El Excel de la Federación ya no trae la hoja «{hoja}». Hojas: {libro.sheet_names}")
    crudo = pd.read_excel(libro, sheet_name=hoja, header=None)
    fila = next((i for i, f in crudo.iterrows() if str(columnas[0]) in [str(v).strip() for v in f.values]), None)
    if fila is None:
        raise ValueError(f"La hoja «{hoja}» cambió: no encuentro el encabezado «{columnas[0]}».")
    tabla = pd.read_excel(libro, sheet_name=hoja, header=fila)
    tabla.columns = [str(c).strip() for c in tabla.columns]
    _comprobar(tabla, columnas, "cafe")
    return tabla[columnas].dropna(subset=[columnas[0], columnas[1]])


def construir_cafe() -> pd.DataFrame:
    """Precio interno diario del café, de la hoja «1. Precio Interno Diario» del Excel de la Federación.

    Una fila por fecha, tal como viene: precio interno base de compra en pesos por carga de
    125 kg de café pergamino seco, y desde 2009 el precio de la almendra sana y el
    incentivo a la calidad, en pesos por kilo. No se quitan fechas repetidas ni se
    rellenan huecos: eso se decide a la vista en el cuaderno.
    """
    contenido, _ = _cafe_excel()
    tabla = _cafe_hoja(contenido, CAFE_HOJA_DIARIA, ["Fecha", "Precio Interno ($/125 Kg)",
                                                    "Precio Almendra Sana ($/Kg)", "Incentivo a la Calidad ($/Kg)"])
    tabla.columns = ["fecha", "precio_interno", "precio_almendra_sana", "incentivo_calidad"]
    tabla["fecha"] = pd.to_datetime(tabla["fecha"]).dt.strftime("%Y-%m-%d")
    if len(tabla) < 8000:
        raise ValueError(f"La hoja diaria trae solo {len(tabla)} filas. Revisa el Excel de la Federación.")
    return tabla.reset_index(drop=True)


def construir_cafe_externo() -> pd.DataFrame:
    """Precio externo (ex dock) mensual del café colombiano, en centavos de dólar por libra.

    Sale de la hoja «3. Precio Ex_Dock Mensual» del mismo Excel. Es mensual: para cruzarlo
    con el precio interno diario hay que decidir cómo.
    """
    contenido, _ = _cafe_excel()
    tabla = _cafe_hoja(contenido, CAFE_HOJA_EXTERNA, ["Mes", "Precio externo"])
    tabla.columns = ["mes", "precio_externo"]
    tabla["mes"] = pd.to_datetime(tabla["mes"]).dt.strftime("%Y-%m")
    return tabla.reset_index(drop=True)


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


# ------------------------------------------------------- Nacer en Colombia
DANE_NACIMIENTOS = {
    2023: {"catalogo": 876, "archivo": "BD-EEVV-Nacimientos-2023.zip", "filas": 515549},
    2024: {"catalogo": 878, "archivo": "BD-EEVV-Nacimientos-2024.zip", "filas": 453901},
}
NACIMIENTOS_COLUMNAS = ["COD_DPTO", "COD_MUNIC", "AREANAC", "SIT_PARTO", "SEXO", "PESO_NAC", "TALLA_NAC",
                        "ANO", "MES", "T_GES", "NUMCONSUL", "TIPO_PARTO", "MUL_PARTO", "APGAR1", "APGAR2",
                        "EDAD_MADRE", "EST_CIVM", "NIV_EDUM", "CODPTORE", "CODMUNRE", "AREA_RES",
                        "N_HIJOSV", "N_EMB", "SEG_SOCIAL"]


def _leer_zip_dane(contenido: bytes) -> pd.DataFrame:
    """Lee la tabla que trae el ZIP del DANE, sea CSV o archivo de Stata."""
    import zipfile

    with zipfile.ZipFile(io.BytesIO(contenido)) as archivo:
        nombres = [n for n in archivo.namelist() if not n.startswith("__MACOSX")]
        planos = [n for n in nombres if n.lower().endswith((".csv", ".txt"))]
        if planos:
            bruto = archivo.read(planos[0])
            texto = bruto.decode("utf-8-sig") if bruto[:3] == b"\xef\xbb\xbf" else bruto.decode("latin-1")
            primera = texto.split("\n", 1)[0]
            separador = max([",", ";", "\t", "|"], key=primera.count)
            return pd.read_csv(io.StringIO(texto), sep=separador, low_memory=False)
        stata = [n for n in nombres if n.lower().endswith(".dta")]
        if stata:
            return pd.read_stata(io.BytesIO(archivo.read(stata[0])), convert_categoricals=False)
    raise ValueError(f"El ZIP del DANE no trae un CSV ni un .dta. Trae: {nombres[:10]}")


def construir_nacimientos(anio: int = 2023) -> pd.DataFrame:
    """Microdatos de nacimientos del DANE (Estadísticas Vitales), un nacimiento por fila.

    El DANE pone un reCAPTCHA antes de cada descarga, así que el ZIP no se puede bajar
    con un programa. Esta función lee el ZIP que bajaste a mano desde la página del
    catálogo y que guardaste en `datos/dane/` (o en `respaldo/`). Si no lo encuentra,
    `descargar` usa la copia del profesor en Google Drive.
    """
    from pathlib import Path

    anio = int(anio)
    if anio not in DANE_NACIMIENTOS:
        raise ValueError(f"Solo hay nacimientos de {sorted(DANE_NACIMIENTOS)}.")
    datos = DANE_NACIMIENTOS[anio]
    raiz = Path(__file__).resolve().parent.parent
    candidatos = [raiz / "datos" / "dane" / datos["archivo"], raiz / "respaldo" / datos["archivo"]]
    zip_local = next((c for c in candidatos if c.exists()), None)
    if zip_local is None:
        raise FileNotFoundError(
            f"El DANE no deja bajar los microdatos con un programa: pide un reCAPTCHA. Entra a "
            f"https://microdatos.dane.gov.co/index.php/catalog/{datos['catalogo']}/get-microdata, "
            f"baja {datos['archivo']} con el navegador y guárdalo en la carpeta datos/dane/ del repositorio.")
    tabla = _leer_zip_dane(zip_local.read_bytes())
    tabla.columns = [str(c).strip().upper() for c in tabla.columns]
    _comprobar(tabla, NACIMIENTOS_COLUMNAS, "nacimientos")
    if abs(len(tabla) - datos["filas"]) > 0.01 * datos["filas"]:
        print(f"   Aviso: el archivo trae {len(tabla):,} nacimientos y el catálogo dice {datos['filas']:,}.")
    return tabla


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


# --------------------------------------------------------------- Radiografías
RADIOGRAFIAS_API = "https://data.mendeley.com/public-api/datasets/rscbjbr9sj/files?folder_id=root&version=2"
RADIOGRAFIAS_ZIP = "ChestXRay2017.zip"
RELEASE_RADIOGRAFIAS = "https://github.com/cmorregof/taller-cd-ml-2026-2/releases/download/datos-radiografias"


def _paciente_radiografia(nombre: str, clase: str) -> str:
    """El paciente sale del nombre del archivo, como lo publicaron los autores.

    Neumonía: person<n>_bacteria_<k>.jpeg o person<n>_virus_<k>.jpeg, y el paciente es person<n>.
    Normal: IM-<n>-<k>.jpeg o NORMAL2-IM-<n>-<k>.jpeg, y el paciente es IM-<n> o NORMAL2-IM-<n>.
    Es la lectura prudente: si las placas de bacteria y las de virus numeran a sus pacientes
    por separado, juntar person<n> une a dos niños distintos, pero nunca parte a uno en dos.
    """
    import re

    if clase == "PNEUMONIA":
        encontrado = re.match(r"^(person\d+)_", nombre)
    else:
        encontrado = re.match(r"^((?:NORMAL2-)?IM-\d+)-", nombre)
    if not encontrado:
        raise ValueError(f"No reconozco el paciente en el nombre {nombre}")
    return f"{clase.lower()}_{encontrado.group(1)}"


def construir_radiografias() -> pd.DataFrame:
    """Las 5.856 radiografías de tórax pediátricas de Kermany y otros (Mendeley Data, versión 2).

    El ZIP original pesa 1,2 GB. Cada placa se lee del ZIP remoto por rango de bytes, se
    comprueba con su CRC32 y se guarda reducida a 256 píxeles en su lado corto, en JPEG,
    dentro de `datos/cache/radiografias/`. No se descarta ninguna. La tabla trae una fila
    por placa, con la partición original de los autores, la clase, el tipo de neumonía y
    el paciente, que sale del nombre del archivo.
    """
    import zipfile
    from .clase05_imagenes import CACHE, ZipRemoto, _ArchivoHTTP, en_paralelo, reducir

    listado = _pedir(RADIOGRAFIAS_API, headers={"Accept": "application/json"}, timeout=120).json()
    ficha = next((f for f in listado if f["filename"] == RADIOGRAFIAS_ZIP), None)
    if ficha is None:
        raise ValueError(f"Mendeley ya no publica {RADIOGRAFIAS_ZIP}. Archivos: {[f['filename'] for f in listado]}")

    class ZipCompleto(ZipRemoto):          # el mismo lector de la clase 5, con la ruta completa como llave
        def __init__(self, url):
            self.url = url
            self.resolver()
            self.indice = {i.filename: i for i in zipfile.ZipFile(_ArchivoHTTP(self.directa)).infolist()
                           if not i.is_dir()}

    print("   Mendeley: leo el índice del ZIP de 1,2 GB…", flush=True)
    remoto = ZipCompleto(ficha["content_details"]["download_url"])
    filas = []
    for ruta, info in remoto.indice.items():
        partes = ruta.split("/")
        if len(partes) != 4 or partes[0] != "chest_xray" or not ruta.endswith(".jpeg"):
            continue                       # se saltan __MACOSX y los .DS_Store
        _, particion, clase, nombre = partes
        filas.append({"archivo": f"{particion}/{clase}/{nombre}", "ruta_zip": ruta,
                      "particion_original": particion, "clase": clase,
                      "tipo": "normal" if clase == "NORMAL" else ("bacteria" if "_bacteria_" in nombre else "virus"),
                      "paciente": _paciente_radiografia(nombre, clase),
                      "bytes_original": info.file_size})
    tabla = pd.DataFrame(filas)
    if len(tabla) != 5856:
        print(f"   Aviso: el ZIP trae {len(tabla)} placas y se esperaban 5.856.")
    carpeta = CACHE / "radiografias"
    for sub in tabla["archivo"].str.rsplit("/", n=1).str[0].unique():
        (carpeta / sub).mkdir(parents=True, exist_ok=True)

    def bajar(fila):
        (carpeta / fila[0]).write_bytes(reducir(remoto.leer(fila[1])))

    pendientes = [(a, r) for a, r in zip(tabla["archivo"], tabla["ruta_zip"]) if not (carpeta / a).exists()]
    en_paralelo(bajar, pendientes, hilos=16, aviso="placas", cada=500)
    tabla = tabla.drop(columns="ruta_zip")
    return tabla.sort_values(["particion_original", "clase", "archivo"]).reset_index(drop=True)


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


# -------------------------------------------------------------------- Ajedrez
AJEDREZ_LICHESS = "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst"
AJEDREZ_HF = ("https://huggingface.co/datasets/Lichess/standard-chess-games/resolve/main/"
              "data/year=2013/month=01/train-00000-of-00001.parquet")
AJEDREZ_PLIES = 10      # cuántas jugadas (de cada bando, contadas por separado) se guardan al comienzo


def _jugadas(texto: str) -> list[str]:
    """Las jugadas de una partida, sin números, comentarios ni resultado."""
    import re

    texto = re.sub(r"\{[^}]*\}", " ", texto)            # comentarios y relojes, si los hay
    texto = re.sub(r"\d+\.(\.\.)?", " ", texto)          # números de jugada: 1. y 1...
    return [t for t in texto.split() if t not in {"1-0", "0-1", "1/2-1/2", "*"}]


def _fila_partida(encabezado: dict, movimientos: str) -> dict:
    jugadas = _jugadas(movimientos)
    numero = lambda v: pd.to_numeric(v, errors="coerce")
    return {
        "partida": str(encabezado.get("Site", "")).rsplit("/", 1)[-1],
        "evento": encabezado.get("Event"),
        "fecha": str(encabezado.get("UTCDate", "")).replace(".", "-"),
        "hora": str(encabezado.get("UTCTime", "")),
        "blancas": encabezado.get("White"), "negras": encabezado.get("Black"),
        "elo_blancas": numero(encabezado.get("WhiteElo")), "elo_negras": numero(encabezado.get("BlackElo")),
        "cambio_elo_blancas": numero(encabezado.get("WhiteRatingDiff")),
        "cambio_elo_negras": numero(encabezado.get("BlackRatingDiff")),
        "eco": encabezado.get("ECO"), "apertura": encabezado.get("Opening"),
        "control": encabezado.get("TimeControl"), "terminacion": encabezado.get("Termination"),
        "resultado": encabezado.get("Result"),
        "jugadas": len(jugadas), "primeras": " ".join(jugadas[:AJEDREZ_PLIES]),
    }


def _ajedrez_pgn(contenido: bytes) -> list[dict]:
    """Lee el PGN comprimido con Zstandard de database.lichess.org."""
    import re
    import zstandard

    texto = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(contenido)).read().decode("utf-8")
    filas = []
    for bloque in re.split(r"\n\n(?=\[Event )", texto.strip()):
        encabezado = dict(re.findall(r'^\[(\w+) "(.*)"\]$', bloque, flags=re.M))
        movimientos = "\n".join(l for l in bloque.splitlines() if l and not l.startswith("["))
        filas.append(_fila_partida(encabezado, movimientos))
    return filas


def construir_ajedrez() -> pd.DataFrame:
    """Las partidas clasificadas de Lichess de enero de 2013, una fila por partida.

    La fuente es el archivo PGN de database.lichess.org (17,8 MB comprimido, CC0). Si
    ese servidor no responde, se usa la copia que la misma Lichess publica en Hugging
    Face (Lichess/standard-chess-games), que trae las mismas partidas en Parquet. De
    cada partida quedan los encabezados del PGN y las primeras jugadas; el resto de la
    partida solo se cuenta.
    """
    try:
        import zstandard  # noqa: F401  (sin él no se puede leer el PGN comprimido)
    except ImportError:
        zstandard = None
    try:
        if zstandard is None:
            raise ImportError("no está instalado el paquete zstandard")
        filas = _ajedrez_pgn(_pedir(AJEDREZ_LICHESS, intentos=2, timeout=300).content)
        print("   Leí el PGN de database.lichess.org.")
    except Exception as error:
        causa = "falta el paquete zstandard" if zstandard is None else f"database.lichess.org no respondió ({type(error).__name__})"
        print(f"   {causa}. Uso la copia de Lichess en Hugging Face.", flush=True)
        crudo = pd.read_parquet(io.BytesIO(_pedir(AJEDREZ_HF, timeout=300).content))
        _comprobar(crudo, ["Site", "White", "Black", "Result", "WhiteElo", "BlackElo", "ECO", "Opening",
                           "TimeControl", "Termination", "UTCDate", "movetext"], "ajedrez")
        filas = [_fila_partida(r, r["movetext"]) for r in crudo.to_dict("records")]
    tabla = pd.DataFrame(filas)
    # Las partidas del archivo de enero son las que terminaron en enero: unas pocas empezaron el 31 de diciembre.
    if tabla["resultado"].isna().any() or not tabla["fecha"].str[:7].isin(["2012-12", "2013-01"]).all():
        raise ValueError("El archivo de partidas no tiene la forma esperada (resultado o fecha).")
    return tabla.sort_values(["fecha", "hora", "partida"]).reset_index(drop=True)


# --------------------------------------------------------------------- Sismos
USGS = "https://earthquake.usgs.gov/fdsnws/event/1/"


def construir_sismos(minlatitud: float = 4.0, maxlatitud: float = 5.9, minlongitud: float = -76.4,
                     maxlongitud: float = -74.6, desde: str = "1900-01-01", magnitud_minima: float = 2.5) -> pd.DataFrame:
    """Catálogo de sismos del USGS dentro de una caja de coordenadas, desde `desde` hasta hoy.

    La caja por defecto rodea a Caldas, Risaralda y Quindío. El servicio FDSN entrega a
    lo sumo 20.000 sismos por consulta, así que si la caja o el periodo dan más, la
    consulta se parte por décadas.
    """
    caja = dict(minlatitude=minlatitud, maxlatitude=maxlatitud, minlongitude=minlongitud,
                maxlongitude=maxlongitud, minmagnitude=magnitud_minima, eventtype="earthquake")
    hoy = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    total = int(_pedir(USGS + "count", params={**caja, "starttime": desde, "endtime": hoy}, timeout=120).text)
    tramos = [(desde, hoy)]
    if total > 18000:
        cortes = pd.date_range(desde, hoy, freq="10YS").strftime("%Y-%m-%d").tolist()
        tramos = list(zip([desde] + cortes, cortes + [hoy]))
    partes = []
    for inicio, fin in tramos:
        texto = _pedir(USGS + "query", params={**caja, "starttime": inicio, "endtime": fin, "format": "csv",
                                                 "orderby": "time-asc"}, timeout=300).text
        if texto.strip():
            partes.append(pd.read_csv(io.StringIO(texto)))
    tabla = pd.concat(partes, ignore_index=True).drop_duplicates("id")
    _comprobar(tabla, ["time", "latitude", "longitude", "depth", "mag", "magType", "id", "place"], "sismos")
    if len(tabla) != total:
        print(f"   Aviso: el conteo del USGS decía {total} sismos y llegaron {len(tabla)}.")
    return tabla.sort_values("time").reset_index(drop=True)


FICHAS = {
    "cafe": {
        "titulo": "Precio interno diario del café colombiano, desde 2003",
        "fuente": "Federación Nacional de Cafeteros, Excel «Precios, área y producción de café», hoja 1. Precio Interno Diario",
        "url": "https://federaciondecafeteros.org/wp/estadisticas-cafeteras/",
        "licencia": "Datos públicos de la Federación Nacional de Cafeteros. Citar la fuente.",
        "constructor": construir_cafe,
        "md5": None,    # la Federación actualiza el archivo cada mes
    },
    "cafe_externo": {
        "titulo": "Precio externo (ex dock) mensual del café colombiano, desde 1913",
        "fuente": "Federación Nacional de Cafeteros, Excel «Precios, área y producción de café», hoja 3. Precio Ex_Dock Mensual",
        "url": "https://federaciondecafeteros.org/wp/estadisticas-cafeteras/",
        "licencia": "Datos públicos de la Federación Nacional de Cafeteros. Citar la fuente.",
        "constructor": construir_cafe_externo,
        "md5": None,
    },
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
    "nacimientos": {
        "titulo": "Estadísticas Vitales del DANE: microdatos de nacimientos (2023 o 2024)",
        "fuente": "DANE, Microdatos, Estadísticas Vitales, catálogos 876 (2023) y 878 (2024)",
        "url": "https://microdatos.dane.gov.co/index.php/catalog/876",
        "licencia": "Uso con cita al DANE. El DANE no permite republicar los archivos.",
        "constructor": construir_nacimientos,
        "md5": None,
        # Copia del profesor en Google Drive, una por año: el DANE pide un reCAPTCHA y no se
        # puede bajar con un programa. Los identificadores se llenan cuando el profesor la suba
        # (archivos nacimientos_anio-2023.csv.gz y nacimientos_anio-2024.csv.gz).
        "respaldo_drive": {"nacimientos_anio-2023": None, "nacimientos_anio-2024": None},
    },
    "kepler": {
        "titulo": "Kepler: tabla cumulative de los 9.564 objetos de interés (KOI)",
        "fuente": "NASA Exoplanet Archive, tabla cumulative, consulta TAP",
        "url": "https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html",
        "licencia": "Datos públicos de la NASA. Citar al NASA Exoplanet Archive y a la misión Kepler.",
        "constructor": construir_kepler,
        "md5": None,
    },
    "radiografias": {
        "titulo": "Radiografías de tórax pediátricas: 5.856 placas, normales y con neumonía",
        "fuente": "Kermany, Zhang y Goldbaum (2018), Mendeley Data, doi:10.17632/rscbjbr9sj.2",
        "url": "https://data.mendeley.com/datasets/rscbjbr9sj/2",
        "documentacion": "https://doi.org/10.1016/j.cell.2018.02.010",
        "licencia": "CC BY 4.0. Citar a los autores.",
        "constructor": construir_radiografias,
        "md5": None,
        # Mendeley le niega a Colab la lectura del ZIP (error 403), aunque le responde el
        # listado. Copia del profesor en un Release del repositorio: la tabla y las 5.856
        # placas ya reducidas, armadas con este mismo constructor desde un computador
        # donde Mendeley sí responde.
        "respaldo_url": f"{RELEASE_RADIOGRAFIAS}/radiografias.csv.gz",
        "sha256_respaldo": "408998282bbc546e68229000b28279ff0572f29056df24ae5f45586718c92c27",
        "respaldo_url_imagenes": f"{RELEASE_RADIOGRAFIAS}/radiografias_imagenes.zip",
        "sha256_imagenes": "cc5830b0b85f056c31f99dc8887e586649f5670090c6830a5a2b2d69751355f0",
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
    "ajedrez": {
        "titulo": "Lichess: partidas clasificadas de enero de 2013, una fila por partida",
        "fuente": "Base de datos abierta de Lichess, lichess_db_standard_rated_2013-01.pgn.zst",
        "url": "https://database.lichess.org",
        "licencia": "CC0. No exige cita, pero se cita a Lichess.",
        "constructor": construir_ajedrez,
        "md5": None,
    },
    "sismos": {
        "titulo": "USGS: catálogo de sismos dentro de una caja de coordenadas",
        "fuente": "Servicio Geológico de los Estados Unidos (USGS), servicio FDSN de eventos",
        "url": "https://earthquake.usgs.gov/fdsnws/event/1/",
        "licencia": "Datos públicos del USGS. Citar el catálogo ANSS ComCat del USGS.",
        "constructor": construir_sismos,
        "md5": None,    # el catálogo se actualiza y revisa todo el tiempo
    },
}
