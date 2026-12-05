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
    for intento in range(intentos):
        try:
            respuesta = requests.get(url, headers=AGENTE, **opciones)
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


FICHAS = {
    "noticias_falsas": {
        "titulo": "Spanish Fake News Corpus: 1.543 noticias en español, verdaderas y falsas",
        "fuente": "Posadas-Durán y colaboradores, Spanish Fake News Corpus, GitHub jpposadas/FakeNewsCorpusSpanish",
        "url": "https://github.com/jpposadas/FakeNewsCorpusSpanish",
        "licencia": "CC BY 4.0. Citar a los autores del corpus.",
        "constructor": construir_noticias_falsas,
        "md5": None,
    },
}
