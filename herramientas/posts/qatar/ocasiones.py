"""Post del Mundial de Qatar: de las ocasiones de cada jugador, cuáles le sirvió un compañero y cuáles se fabricó solo.

Corre las celdas del cuaderno de clase hasta el gol esperado fuera de muestra (el mismo modelo, sin cambios) y le agrega
a cada remate una marca que StatsBomb anota y el cuaderno no usa: si el remate vino de un pase de un compañero
(`shot.key_pass_id`). Se corre desde la raíz del repositorio.

    python herramientas/posts/qatar/ocasiones.py     -> documentos/posts/qatar/jugadores.csv (agregado por jugador; el remate a remate no se redistribuye)
"""
import json, sys, warnings, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings("ignore"); os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
from taller import fuentes_clase04 as f4
SALIDA = Path("documentos/posts/qatar"); SALIDA.mkdir(parents=True, exist_ok=True)

# 1. El cuaderno, tal cual, hasta la celda que calcula el gol esperado fuera de muestra
nb = json.load(open("clases/04_desbalance/04a_el_mundial_de_qatar.ipynb"))
espacio = {"display": lambda *a, **k: None, "__name__": "__main__"}
for celda in nb["cells"]:
    if celda["cell_type"] != "code": continue
    fuente = "".join(celda["source"])
    exec(compile(fuente, "cuaderno", "exec"), espacio)
    if "fuera_de_muestra" in espacio and "jugadores" in espacio: break
juego, elegido = espacio["juego"], espacio["elegido"]
print("Modelo del cuaderno:", elegido, "| remates en juego:", len(juego), "| goles:", int(juego.gol.sum()))

# 2. La marca del pase previo, leída de los mismos archivos de eventos
def pases_de(partido):
    filas = []
    for e in f4._json(f"{f4.STATSBOMB}/events/{partido}.json"):
        if e["type"]["name"] == "Shot":
            filas.append({"partido": partido, "periodo": e["period"], "minuto": e["minute"], "segundo": e["second"], "jugador": e["player"]["name"],
                          "servido": int("key_pass_id" in e["shot"])})
    return filas
with ThreadPoolExecutor(8) as grupo:
    marcas = pd.DataFrame([f for filas in grupo.map(pases_de, sorted(juego.partido.unique())) for f in filas])
llave = ["partido", "periodo", "minuto", "segundo", "jugador"]
assert not marcas.duplicated(llave).any() and not juego.duplicated(llave).any()
antes = len(juego); juego = juego.merge(marcas, on=llave, how="left", validate="one_to_one")
assert len(juego) == antes and juego.servido.notna().all()

sin_penales = juego[juego["tipo"] != "Penalty"].copy()
print(f"Sin penales: {len(sin_penales)} remates | servidos por un compañero: {sin_penales.servido.mean() * 100:.1f} %")
print(sin_penales.groupby("servido").agg(remates=("gol", "size"), goles=("gol", "sum"), xg=("xg", "sum"), xg_por_remate=("xg", "mean")).round(3).to_string())
print(sin_penales.groupby(["tipo", "servido"]).size().unstack(fill_value=0).to_string())

# 3. Por jugador
sin_penales["xg_propio"] = sin_penales.xg * (1 - sin_penales.servido); sin_penales["xg_servido"] = sin_penales.xg * sin_penales.servido
j = sin_penales.groupby(["jugador", "equipo"]).agg(remates=("gol", "size"), goles=("gol", "sum"), xg=("xg", "sum"), xg_propio=("xg_propio", "sum"), xg_servido=("xg_servido", "sum"),
                                                   remates_propios=("servido", lambda s: int((1 - s).sum())), partidos=("partido", "nunique")).reset_index()
j["parte_propia"] = j.xg_propio / j.xg
j.sort_values("xg", ascending=False).round(3).to_csv(SALIDA / "jugadores.csv", index=False)
pd.set_option("display.width", 220)
print("\nLos que más ocasiones tuvieron:"); print(j.sort_values("xg", ascending=False).head(12).round(2).to_string(index=False))
print("\nLos que más ocasiones se fabricaron solos:"); print(j.sort_values("xg_propio", ascending=False).head(12).round(2).to_string(index=False))
