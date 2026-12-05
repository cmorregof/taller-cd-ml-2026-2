"""Genera los cuadernos de arranque del proyecto final en proyectos/final/."""
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from molde import RAIZ, cuaderno
from final_molde import celdas
from final_noticias import NOTICIAS

MUNDOS = [NOTICIAS]

destino = RAIZ / "proyectos" / "final"
destino.mkdir(parents=True, exist_ok=True)
for mundo in MUNDOS:
    nbf.write(cuaderno(celdas(mundo), False), destino / f"{mundo['archivo']}.ipynb")
    print("Escrito", mundo["archivo"])
