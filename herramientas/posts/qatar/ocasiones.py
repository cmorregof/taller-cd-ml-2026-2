"""Post del Mundial de Qatar: de las ocasiones de cada jugador, cuáles le sirvió un compañero, cuáles remató sin pase previo y cuáles les sirvió él a otros, con minutos y puesto.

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

# 2. De los mismos archivos de eventos: la marca del pase previo, quién dio ese pase, y los minutos y el puesto de cada jugador
def linea(puesto):
    if puesto == "Goalkeeper": return "arquero"
    if "Back" in puesto: return "defensa"
    if "Midfield" in puesto: return "mediocampista"
    return "delantero"                                   # extremos, mediapuntas por fuera y delanteros
def reloj(t): m, s = t.split(":"); return int(m) + int(s) / 60
def de_un_partido(partido):
    eventos = f4._json(f"{f4.STATSBOMB}/events/{partido}.json")
    autor = {e["id"]: e["player"]["name"] for e in eventos if e["type"]["name"] == "Pass"}
    fin = max(e["minute"] + e["second"] / 60 for e in eventos if e["period"] < 5)
    remates = [{"partido": partido, "periodo": e["period"], "minuto": e["minute"], "segundo": e["second"], "jugador": e["player"]["name"],
                "servido": int("key_pass_id" in e["shot"]), "asistente": autor.get(e["shot"].get("key_pass_id"))}
               for e in eventos if e["type"]["name"] == "Shot"]
    tramos = [{"jugador": j["player_name"], "equipo": equipo["team_name"], "linea": linea(p["position"]),
               "minutos": (reloj(p["to"]) if p["to"] else fin) - reloj(p["from"])}
              for equipo in f4._json(f"{f4.STATSBOMB}/lineups/{partido}.json") for j in equipo["lineup"] for p in j["positions"] if p["from_period"] < 5]
    return remates, tramos
with ThreadPoolExecutor(8) as grupo:
    partes = list(grupo.map(de_un_partido, sorted(juego.partido.unique())))
marcas = pd.DataFrame([f for r, _ in partes for f in r]); tramos = pd.DataFrame([f for _, t in partes for f in t])
llave = ["partido", "periodo", "minuto", "segundo", "jugador"]
assert not marcas.duplicated(llave).any() and not juego.duplicated(llave).any()
antes = len(juego); juego = juego.merge(marcas, on=llave, how="left", validate="one_to_one")
assert len(juego) == antes and juego.servido.notna().all()

sin_penales = juego[juego["tipo"] != "Penalty"].copy()
print(f"Sin penales: {len(sin_penales)} remates | servidos por un compañero: {sin_penales.servido.mean() * 100:.1f} %")

# 3. Por jugador: lo que remata, lo que remata sin pase previo y lo que les sirve a otros
sin_penales["xg_propio"] = sin_penales.xg * (1 - sin_penales.servido)
remata = sin_penales.groupby("jugador").agg(remates=("gol", "size"), goles=("gol", "sum"), xg=("xg", "sum"), xg_sin_pase=("xg_propio", "sum"))
sirve = sin_penales.dropna(subset=["asistente"]).groupby("asistente").agg(pases_de_remate=("gol", "size"), asistencias=("gol", "sum"), xg_servido_a_otros=("xg", "sum"))
minutos = tramos.groupby(["jugador", "equipo"]).minutos.sum().reset_index()
puesto = tramos.groupby(["jugador", "linea"]).minutos.sum().reset_index().sort_values("minutos").groupby("jugador").linea.last()
j = minutos.join(puesto, on="jugador").join(remata, on="jugador").join(sirve, on="jugador").fillna(0)
j["crea"] = j.xg_sin_pase + j.xg_servido_a_otros            # ocasiones que nacen del jugador: las que se arma y las que les pone a otros
j["recibe"] = j.xg - j.xg_sin_pase                           # ocasiones que le pone un compañero
for c in ("xg", "crea", "recibe", "xg_servido_a_otros"): j[c + "_90"] = j[c] / j.minutos * 90
assert abs(j.xg.sum() - sin_penales.xg.sum()) < 1e-6 and abs(j.xg_servido_a_otros.sum() - sin_penales.loc[sin_penales.servido == 1, "xg"].sum()) < 1e-6
j.sort_values("crea", ascending=False).round(3).to_csv(SALIDA / "jugadores.csv", index=False)
pd.set_option("display.width", 250); cols = ["jugador", "equipo", "minutos", "remates", "goles", "xg", "xg_sin_pase", "pases_de_remate", "asistencias", "xg_servido_a_otros", "crea", "crea_90"]
print(len(j), "jugadores con minutos |", j.linea.value_counts().to_dict())
for l in ("mediocampista", "defensa", "delantero"):
    f = j[(j.linea == l) & (j.minutos >= 270)]
    print(f"\n{l.upper()}S con 270 minutos o más ({len(f)}): los que más ocasiones crearon"); print(f.sort_values("crea", ascending=False).head(10)[cols].round(2).to_string(index=False))
    print("por 90 minutos:"); print(f.sort_values("crea_90", ascending=False).head(6)[["jugador", "equipo", "minutos", "crea", "crea_90"]].round(2).to_string(index=False))
