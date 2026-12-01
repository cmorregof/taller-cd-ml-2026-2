"""Serie semanal de dengue por departamento de ocurrencia, 2007 a 2024. Escribe datos/dengue_semanal_departamentos.csv.

    python herramientas/construir_dengue_departamentos.py

La usa el cuaderno de Métodos Numéricos `cursos/metodos_numericos/sir_dengue_por_departamento.ipynb`, que la lee ya
procesada para no depender de que datos.gov.co responda el día de la clase. Este script es para reconstruirla.

Fuente: conteos semanales por municipio de ocurrencia que publica el Instituto Nacional de Salud en datos.gov.co.
  2007-2021: «Datos de Vigilancia en Salud Pública de Colombia», 4hyg-wa9d (CC BY-SA 4.0)
  2022-2024: «SIVIGILA», wns8-p38i (CC BY 4.0)
Se suman dengue (210) y dengue grave (220). La mortalidad por dengue (580) queda fuera porque esas personas ya están
contadas como casos. Quedan fuera también «Exterior» y «Procedencia desconocida», que no son departamentos.
Por la licencia del primer conjunto, el CSV que resulta se publica bajo CC BY-SA 4.0.
"""
import io, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd

SALIDA = Path(__file__).resolve().parents[1] / "datos" / "dengue_semanal_departamentos.csv"
CONSULTA = ("select cod_dpto_o, departamento_ocurrencia, ano, semana, sum(conteo) as casos "
            "where cod_eve in ('210','220') group by cod_dpto_o, departamento_ocurrencia, ano, semana limit 100000")

def bajar(conjunto):
    url = f"https://www.datos.gov.co/resource/{conjunto}.csv?" + urllib.parse.urlencode({"$query": CONSULTA})
    return pd.read_csv(io.BytesIO(urllib.request.urlopen(url, timeout=300).read()), dtype={"cod_dpto_o": str})

def inicio_semana(ano, semana):
    """Domingo en que empieza la semana epidemiológica: la semana 1 es la que contiene el 4 de enero."""
    e4 = pd.Timestamp(year=int(ano), month=1, day=4)
    return e4 - pd.Timedelta(days=(e4.dayofweek + 1) % 7) + pd.Timedelta(weeks=int(semana) - 1)

if __name__ == "__main__":
    viejo, nuevo = bajar("4hyg-wa9d"), bajar("wns8-p38i")
    print("2022 en los dos conjuntos:", int(viejo[viejo.ano == 2022].casos.sum()), "y", int(nuevo[nuevo.ano == 2022].casos.sum()))
    t = pd.concat([viejo[viejo.ano <= 2021], nuevo], ignore_index=True)
    t["cod_dpto"] = t.cod_dpto_o.astype(int)
    t = t[~t.cod_dpto.isin([0, 1])]                                 # 0: procedencia desconocida, 1: exterior
    t["semana_inicio"] = [inicio_semana(a, s) for a, s in zip(t.ano, t.semana)]
    nombres = t.groupby("cod_dpto").departamento_ocurrencia.agg(lambda s: s.mode().iloc[0])
    semanas = pd.date_range(inicio_semana(2007, 1), inicio_semana(2024, 52), freq="7D")
    filas = []
    for cod, grupo in t.groupby("cod_dpto"):
        s = grupo.groupby("semana_inicio").casos.sum().reindex(semanas, fill_value=0).astype(int)
        filas.append(pd.DataFrame({"semana_inicio": semanas.date, "cod_dpto": cod, "departamento": nombres[cod], "casos": s.values}))
    salida = pd.concat(filas, ignore_index=True)
    assert salida.casos.sum() == t[t.semana_inicio.between(semanas[0], semanas[-1])].casos.sum()
    SALIDA.parent.mkdir(exist_ok=True)
    salida.to_csv(SALIDA, index=False)
    print(f"{SALIDA.name}: {len(salida)} filas, {salida.departamento.nunique()} departamentos, {len(semanas)} semanas "
          f"({semanas[0].date()} a {semanas[-1].date()}), {salida.casos.sum():,} casos, {SALIDA.stat().st_size / 1e6:.2f} MB")
    print(salida.groupby("departamento").casos.sum().sort_values(ascending=False).to_string())
