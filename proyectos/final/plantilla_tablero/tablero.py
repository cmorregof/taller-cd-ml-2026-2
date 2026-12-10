"""Plantilla del tablero del proyecto final.

Para verlo en tu computador:   streamlit run tablero.py
El tablero no descarga ni modela nada. Lee una tabla pequeña, `datos_tablero.csv`, que tu
cuaderno guarda al final con los resultados que quieres mostrar. Así el tablero y el
cuaderno siempre dicen lo mismo.

Lo que debes cambiar está marcado con CAMBIA. El ejemplo usa el mundo de Noticias falsas.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

# CAMBIA: el título, a quién le hablas y tu decisión en tres frases.
TITULO = "Noticias falsas: ¿qué temas revisar primero?"
PARA_QUIEN = "Para la jefa de verificación del medio."
DECISION = [
    "Qué recomiendo: escribe aquí tu recomendación.",
    "Por qué: escribe aquí la razón, con su cifra.",
    "Qué tan seguro estoy y qué lo cambiaría: escribe aquí tu salvedad.",
]
FUENTE = "Spanish Fake News Corpus, Posadas-Durán y colaboradores. Elaboración propia."

st.set_page_config(page_title=TITULO, layout="wide")


@st.cache_data
def cargar():
    return pd.read_csv(Path(__file__).parent / "datos_tablero.csv")


datos = cargar()
categoricas = [c for c in datos.columns if datos[c].dtype == object or str(datos[c].dtype) in ("str", "string", "category")]
numericas = [c for c in datos.columns if pd.api.types.is_numeric_dtype(datos[c])]

st.title(TITULO)
st.caption(PARA_QUIEN)

# La barra lateral es donde quien decide cambia las opciones.
# CAMBIA: deja solo las opciones que tengan sentido en tu mundo.
st.sidebar.header("Opciones")
filtro = st.sidebar.selectbox("Filtrar por", categoricas, index=0)
valores = st.sidebar.multiselect(f"Valores de {filtro}", sorted(datos[filtro].unique()), default=sorted(datos[filtro].unique()))
grupo = st.sidebar.selectbox("Agrupar por", categoricas, index=min(1, len(categoricas) - 1))
medida = st.sidebar.selectbox("Medida", numericas, index=len(numericas) - 1)
resumen = st.sidebar.radio("Cómo se resume la medida", ["promedio", "suma"], horizontal=True)

vista = datos[datos[filtro].isin(valores)]
if vista.empty:
    st.warning("Con esas opciones no queda ningún dato. Escoge al menos un valor.")
    st.stop()

tabla = vista.groupby(grupo)[medida].agg("mean" if resumen == "promedio" else "sum").sort_values(ascending=False)

# Tres cifras arriba. CAMBIA: pon las tres que quien decide debe ver primero.
izquierda, centro, derecha = st.columns(3)
izquierda.metric("Filas en la vista", f"{len(vista):,}".replace(",", "."))
centro.metric(f"{grupo} con el valor más alto", str(tabla.index[0]))
derecha.metric(f"{medida} ({resumen})", f"{tabla.iloc[0]:,.1f}".replace(",", "X").replace(".", ",").replace("X", "."))

st.subheader(f"{medida} por {grupo}")
st.bar_chart(tabla)

st.subheader("La decisión en tres frases")
for frase in DECISION:
    st.markdown(f"- {frase}")

with st.expander("Ver la tabla"):
    st.dataframe(vista)

st.caption(f"Fuente: {FUENTE}")
