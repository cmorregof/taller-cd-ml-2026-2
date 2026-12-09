"""Genera los cuadernos de arranque del proyecto final en proyectos/final/."""
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from molde import RAIZ, cuaderno
from final_molde import celdas
import importlib

# Cada mundo vive en su archivo herramientas/final_<mundo>.py, en el orden de los enunciados.
MODULOS = [("final_cafe", "CAFE"), ("final_dolar", "DOLAR"), ("final_nacimientos", "NACIMIENTOS"), ("final_exoplanetas", "EXOPLANETAS"),
           ("final_radiografias", "RADIOGRAFIAS"), ("final_noticias", "NOTICIAS"), ("final_soplos", "SOPLOS"),
           ("final_variantes", "VARIANTES"), ("final_ajedrez", "AJEDREZ"), ("final_sismos", "SISMOS")]
MUNDOS = [getattr(importlib.import_module(modulo), nombre) for modulo, nombre in MODULOS]

# Para generar uno solo: python herramientas/construir_final.py p02_el_dolar
if len(sys.argv) > 1:
    MUNDOS = [m for m in MUNDOS if m["archivo"] in sys.argv[1:]]

destino = RAIZ / "proyectos" / "final"
destino.mkdir(parents=True, exist_ok=True)
for mundo in MUNDOS:
    nbf.write(cuaderno(celdas(mundo), False), destino / f"{mundo['archivo']}.ipynb")
    print("Escrito", mundo["archivo"])
