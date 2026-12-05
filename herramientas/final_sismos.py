"""Mundo 10 del proyecto final: Sismos."""
from final_molde import del_enunciado

SISMOS = dict(
    **del_enunciado(10),
    archivo="p10_sismos",
    titulo="Sismos",
    objetivo="Estimar una frecuencia y una probabilidad a partir de un catálogo de eventos raros, y explicar por qué se puede estimar cuántos y no cuándo.",
    enfoque="Procesos de conteo en el espacio y el tiempo.",
    fuente="El catálogo lo publica el [Servicio Geológico de los Estados Unidos](https://earthquake.usgs.gov/earthquakes/search/) (USGS) y se consulta por su [servicio FDSN](https://earthquake.usgs.gov/fdsnws/event/1/). Lee qué significan las columnas en la [documentación del formato](https://earthquake.usgs.gov/data/comcat/index.php) y fíjate en `magType`.",
    carga='''
# La caja de coordenadas rodea a Caldas, Risaralda y Quindío. Cámbiala aquí: cada caja queda en su propia copia.
CAJA = dict(minlatitud=4.0, maxlatitud=5.9, minlongitud=-76.4, maxlongitud=-74.6)

sismos = descargar("sismos", **CAJA)
sismos["time"] = pd.to_datetime(sismos["time"], format="ISO8601")
print("Filas:", len(sismos), "| columnas:", list(sismos.columns))
sismos[["time", "latitude", "longitude", "depth", "mag", "magType", "place"]].head(3)
''',
    vistazo_md="El catálogo trae sismos de magnitud 2,5 o más dentro de la caja. Antes de contar hay que ver dónde caen, qué tan profundos son y cómo cambia con los años la magnitud más pequeña que el catálogo alcanza a registrar.",
    vistazo='''
print(f"Del {sismos['time'].min():%Y-%m-%d} al {sismos['time'].max():%Y-%m-%d}")
print("\\nTipos de magnitud:")
print(sismos["magType"].value_counts().to_string())
print("\\nLos sismos de magnitud 6 o más:")
display(sismos.loc[sismos["mag"] >= 6, ["time", "mag", "depth", "place"]])

fig, ejes = plt.subplots(1, 3, figsize=(15, 4))
puntos = ejes[0].scatter(sismos["longitude"], sismos["latitude"], s=3 ** sismos["mag"] / 3, c=sismos["depth"], cmap="viridis", alpha=0.7)
fig.colorbar(puntos, ax=ejes[0], label="profundidad (km)")
ejes[0].set(title="Dónde (tamaño: magnitud; color: profundidad)", xlabel="longitud", ylabel="latitud")
ejes[1].scatter(sismos["time"], sismos["mag"], s=6)
ejes[1].set(title="Magnitud en el tiempo", ylabel="magnitud")
ejes[2].hist(sismos["depth"], bins=40)
ejes[2].set(title="Profundidad", xlabel="km", ylabel="sismos")
plt.tight_layout(); plt.show()
''',
    base_md="La unidad es un año: cuántos sismos de magnitud `UMBRAL` o más hubo dentro de la caja. Los años sin sismos cuentan como cero. El año en curso no entra, porque está incompleto. La partición sigue al calendario: entrenamiento de `INICIO` a 2010, validación de 2011 a 2018 y prueba de 2019 a 2025. `INICIO` es una decisión tuya, que depende de desde cuándo creas que el catálogo está completo para esa magnitud. La métrica es el error absoluto medio en sismos por año. Hay dos líneas base: el promedio anual del entrenamiento y «el año entrante igual que este año». Las dos se miden sobre los mismos años, así que el primer año, que no tiene año anterior, queda por fuera. Ojo con las réplicas: un sismo grande trae varios más en pocos días, y los conteos de ese año no son independientes.",
    base='''
UMBRAL, INICIO = 4.0, 1973
ULTIMO = 2025          # el último año completo; fijo, para que la prueba no cambie con el día en que corras

anios = pd.RangeIndex(INICIO, ULTIMO + 1, name="anio")
conteo = (sismos[sismos["mag"] >= UMBRAL].groupby(sismos["time"].dt.year).size()
          .reindex(anios, fill_value=0).rename("sismos"))
periodo = pd.Series(np.where(anios <= 2010, "entrenamiento", np.where(anios <= 2018, "validación", "prueba")), index=anios)

promedio = conteo[periodo == "entrenamiento"].mean()
pronosticos = pd.DataFrame({"real": conteo, "promedio del entrenamiento": promedio,
                            "igual que el año anterior": conteo.shift(1)})
errores = pronosticos.drop(columns="real").sub(pronosticos["real"], axis=0).abs().dropna()   # los mismos años para las dos
tabla = errores.groupby(periodo).mean().loc[["entrenamiento", "validación", "prueba"]].round(2)
tabla["años evaluados"] = periodo[errores.index].value_counts()
tabla["sismos por año, en promedio"] = conteo.groupby(periodo).mean().round(2)
print(f"Promedio anual de sismos de magnitud {UMBRAL} o más, {INICIO} a 2010: {promedio:.2f}")
display(tabla)

from matplotlib.patches import Patch
colores = {"entrenamiento": PALETA[0], "validación": PALETA[2], "prueba": PALETA[1]}
conteo.plot.bar(figsize=(13, 3), color=[colores[p] for p in periodo])
plt.axhline(promedio, color="black", lw=1, ls="--")
plt.legend(handles=[Patch(color=c, label=n) for n, c in colores.items()], fontsize=8)
plt.title(f"Sismos de magnitud {UMBRAL} o más por año (línea: promedio del entrenamiento)"); plt.xlabel("")
plt.xticks(range(0, len(anios), 5), anios[::5], rotation=0); plt.show()
''',
)
