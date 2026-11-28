"""Serie semanal de dengue en todo Caldas, 2007 a 2024. Escribe documentos/posts/dengue_caldas/serie.csv y municipios.csv.

Fuente: conteos semanales por municipio de ocurrencia que publica el Instituto Nacional de Salud en datos.gov.co.
  2007-2021: «Datos de Vigilancia en Salud Pública de Colombia» (4hyg-wa9d)
  2022-2024: «SIVIGILA» (wns8-p38i)
Los dos conjuntos comparten 2022 y coinciden (182 casos). Se suman dengue (210) y dengue grave (220).
La mortalidad por dengue (580) queda fuera porque esas personas ya están contadas como casos.

A diferencia de Bucaramanga, aquí no hay fichas: el INS publica el conteo por semana epidemiológica, ya depurado.
"""
import io, sys, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd
SALIDA = Path(__file__).resolve().parents[3] / "documentos" / "posts" / "dengue_caldas"
CONSULTA = ("select cod_eve,semana,ano,cod_mun_o,municipio_ocurrencia,conteo "
            "where cod_eve in ('210','220') and cod_dpto_o='17' limit 50000")

def bajar(conjunto):
    url = f"https://www.datos.gov.co/resource/{conjunto}.csv?" + urllib.parse.urlencode({"$query": CONSULTA})
    return pd.read_csv(io.BytesIO(urllib.request.urlopen(url, timeout=120).read()))

def inicio_semana(ano, semana):
    """Domingo en que empieza la semana epidemiológica: la semana 1 es la que contiene el 4 de enero."""
    e4 = pd.Timestamp(year=int(ano), month=1, day=4)
    return e4 - pd.Timedelta(days=(e4.dayofweek + 1) % 7) + pd.Timedelta(weeks=int(semana) - 1)

if __name__ == "__main__":
    viejo, nuevo = bajar("4hyg-wa9d"), bajar("wns8-p38i")
    print("2022 en el conjunto viejo:", int(viejo[viejo.ano == 2022].conteo.sum()), "| en el nuevo:", int(nuevo[nuevo.ano == 2022].conteo.sum()))
    t = pd.concat([viejo[viejo.ano <= 2021], nuevo], ignore_index=True)
    t["fecha"] = [inicio_semana(a, s) for a, s in zip(t.ano, t.semana)]
    s = t.groupby("fecha").conteo.sum()
    s = s.reindex(pd.date_range(inicio_semana(2007, 1), inicio_semana(2024, 52), freq="7D"), fill_value=0).astype(int)
    assert s.sum() == t.conteo.sum()
    SALIDA.mkdir(parents=True, exist_ok=True)
    s.to_csv(SALIDA / "serie.csv", header=["casos"])
    t["municipio"] = t.municipio_ocurrencia.str.title()
    mun = t.pivot_table(index="municipio", columns="ano", values="conteo", aggfunc="sum", fill_value=0)
    mun["total"] = mun.sum(axis=1); mun.sort_values("total", ascending=False).to_csv(SALIDA / "municipios.csv")
    print(len(s), "semanas,", s.index[0].date(), "a", s.index[-1].date(), "|", int(s.sum()), "casos | semanas en cero:", int((s == 0).sum()))
    print(s.groupby(s.index.year).agg(["sum", "max", "idxmax"]).to_string())
    print(mun.sort_values("total", ascending=False)[["total", 2010, 2024]].head(12).to_string())
