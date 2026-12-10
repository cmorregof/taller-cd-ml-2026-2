# Plantilla del tablero

Esta carpeta trae un tablero mínimo en Streamlit para el proyecto final. Cópiala a tu repositorio y adáptala a tu mundo.

## Cómo funciona

El tablero no descarga ni modela nada. Lee una tabla pequeña, `datos_tablero.csv`, que tu cuaderno guarda al final. Así el tablero muestra lo mismo que el cuaderno y abre en segundos.

En la última celda de tu cuaderno:

```python
resultados.to_csv("datos_tablero.csv", index=False)   # la tabla que quieres mostrar
```

La tabla del ejemplo sale del mundo de Noticias falsas: una fila por archivo y tema, con el número de noticias, cuántas son falsas y el largo mediano del texto.

## Lo que debes cambiar

1. `datos_tablero.csv`, por la tabla de tu proyecto. Que tenga al menos una columna de texto para agrupar y una numérica para medir.
2. En `tablero.py`, las líneas marcadas con `CAMBIA`: el título, a quién le hablas, tu decisión en tres frases, la fuente y las opciones de la barra lateral.
3. Las tres cifras de arriba, para que sean las que quien decide debe ver primero.

## Cómo verlo en tu computador

```bash
pip install -r requirements.txt
streamlit run tablero.py
```

## Cómo desplegarlo

1. Sube a tu repositorio de GitHub los tres archivos: `tablero.py`, `datos_tablero.csv` y `requirements.txt`.
2. Entra a [share.streamlit.io](https://share.streamlit.io) con tu cuenta de GitHub.
3. Crea una aplicación nueva y escoge tu repositorio, la rama y el archivo `tablero.py`.
4. Copia el enlace público en el README de tu repositorio. Ese enlace es el que se abre en la sustentación.

El repositorio debe ser público para desplegar gratis.
