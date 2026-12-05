"""Mundo 4 del proyecto final: Exoplanetas."""
from final_molde import del_enunciado

EXOPLANETAS = dict(
    **del_enunciado(4),
    archivo="p04_exoplanetas",
    titulo="Exoplanetas",
    objetivo="Clasificar con una tabla ancha en la que varias columnas ya traen la respuesta, y convertir una probabilidad en una lista ordenada con un presupuesto fijo.",
    enfoque="Machine Learning, clasificación tabular y ordenamiento.",
    fuente="La tabla la mantiene el [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu). Lee la [descripción de sus columnas](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html) y busca qué significa cada valor de `koi_disposition`.",
    carga='''
kepler = descargar("kepler")
print("Filas:", len(kepler), "| columnas:", kepler.shape[1])
kepler[["kepid", "kepoi_name", "kepler_name", "koi_disposition", "koi_period", "koi_prad", "koi_depth"]].head(3)
''',
    vistazo_md="La respuesta está en `koi_disposition`. Antes de mirar cualquier variable conviene ver cuántos objetos hay de cada clase y comprobar con los propios datos por qué algunas columnas están prohibidas. También importa que una misma estrella (`kepid`) puede tener varios objetos de interés.",
    vistazo='''
print("Disposición de los objetos:")
print(kepler["koi_disposition"].value_counts().to_string())

# Las columnas prohibidas, vistas con los datos.
print("\\nDisposición final contra la disposición del pipeline (koi_pdisposition):")
display(pd.crosstab(kepler["koi_disposition"], kepler["koi_pdisposition"]))
print("Proporción con nombre de planeta (kepler_name) en cada clase:")
print(kepler["kepler_name"].notna().groupby(kepler["koi_disposition"]).mean().round(3).to_string())
print("\\nPromedio de koi_score en cada clase:")
print(kepler.groupby("koi_disposition")["koi_score"].mean().round(3).to_string())
banderas = [c for c in kepler.columns if c.startswith("koi_fpflag")]
print("\\nObjetos con alguna bandera de falso positivo encendida, por clase:")
print((kepler[banderas].sum(axis=1) > 0).groupby(kepler["koi_disposition"]).mean().round(3).to_string())

objetos_por_estrella = kepler.groupby("kepid").size()
print(f"\\nEstrellas: {len(objetos_por_estrella)} | con más de un objeto: {(objetos_por_estrella > 1).sum()}")

fig, ejes = plt.subplots(1, 3, figsize=(14, 3.6))
for eje, columna, titulo in zip(ejes, ["koi_period", "koi_prad", "koi_model_snr"],
                                ["Periodo orbital (días)", "Radio del planeta (radios terrestres)", "Señal sobre ruido"]):
    for clase in ["CONFIRMED", "FALSE POSITIVE"]:
        valores = kepler.loc[kepler["koi_disposition"] == clase, columna].dropna()
        eje.hist(np.log10(valores[valores > 0]), bins=50, alpha=0.6, label=clase.lower())
    eje.set(title=titulo, xlabel="log10")
ejes[0].legend()
plt.tight_layout(); plt.show()
''',
    base_md="Solo los confirmados y los falsos positivos tienen respuesta. Los candidatos quedan aparte para la decisión. La partición es 60, 20 y 20 por ciento, y se hace por estrella: todos los objetos de una misma estrella caen en la misma parte, porque comparten las medidas de la estrella. La métrica de arranque es la exactitud, y como las clases no están equilibradas se reporta también el área bajo la curva ROC. Hay dos líneas base: decir siempre la clase más frecuente y una regla con una sola columna, el radio estimado, con el umbral que mejor separa en entrenamiento. La última columna habla el idioma de la decisión: si se escogieran los 20 objetos de menor radio, ¿cuántos serían falsos positivos? Ojo: la regla del radio puede quedar por debajo de la clase mayoritaria en exactitud y aun así ordenar mejor que el azar. Además de las prohibidas, la lista `NO_SON_SENAL` reúne identificadores y columnas de procedencia que separan las clases por cómo se hizo el catálogo y no por la señal.",
    base='''
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score

PROHIBIDAS = ["koi_disposition", "koi_pdisposition", "koi_score", "koi_comment", "kepler_name",
              *[c for c in kepler.columns if c.startswith("koi_fpflag")]]
# Identificadores y columnas de procedencia: no miden la señal, pero cambian con el proceso de catalogación.
# El número del KOI, por ejemplo, sigue el orden de descubrimiento. Decide tú si alguna entra y justifícalo.
NO_SON_SENAL = ["kepid", "kepoi_name", "koi_vet_stat", "koi_vet_date", "koi_disp_prov", "koi_tce_delivname",
                "koi_parm_prov", "koi_sparprov", "koi_fittype", *[c for c in kepler.columns if c.startswith("koi_datalink")]]

candidatos = kepler[kepler["koi_disposition"] == "CANDIDATE"].copy()           # para la decisión
etiquetados = kepler[kepler["koi_disposition"] != "CANDIDATE"].copy()
etiquetados["falso"] = (etiquetados["koi_disposition"] == "FALSE POSITIVE").astype(int)

primera = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=2026)
i_ent, i_resto = next(primera.split(etiquetados, groups=etiquetados["kepid"]))
entrenamiento, resto = etiquetados.iloc[i_ent], etiquetados.iloc[i_resto]
segunda = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=2026)
i_val, i_pru = next(segunda.split(resto, groups=resto["kepid"]))
validacion, prueba = resto.iloc[i_val], resto.iloc[i_pru]
partes = {"entrenamiento": entrenamiento, "validación": validacion, "prueba": prueba}
from itertools import combinations
assert all(not set(a["kepid"]) & set(b["kepid"]) for a, b in combinations(partes.values(), 2)), "una estrella quedó en dos partes"
print({n: len(t) for n, t in partes.items()}, "| candidatos aparte:", len(candidatos))

# Línea base 1: siempre la clase más frecuente del entrenamiento.
mayoritaria = int(entrenamiento["falso"].mean() >= 0.5)

# Línea base 2: falso positivo si el radio estimado pasa de un umbral escogido en entrenamiento.
radio_ent = entrenamiento["koi_prad"].fillna(entrenamiento["koi_prad"].median())
umbrales = np.quantile(radio_ent, np.linspace(0.05, 0.95, 37))
umbral = umbrales[int(np.argmax([((radio_ent > u) == entrenamiento["falso"]).mean() for u in umbrales]))]

filas = {}
for nombre, t in partes.items():
    radio = t["koi_prad"].fillna(entrenamiento["koi_prad"].median())
    filas[nombre] = {"exactitud, siempre la mayoritaria": round((t["falso"] == mayoritaria).mean() * 100, 1),
                     "exactitud, regla del radio": round(((radio > umbral) == t["falso"]).mean() * 100, 1),
                     "AUC, radio como puntaje": round(roc_auc_score(t["falso"], radio), 3),
                     "falsos positivos entre los 20 de menor radio": int(t.loc[radio.nsmallest(20).index, "falso"].sum())}
print(f"Clase mayoritaria: {'falso positivo' if mayoritaria else 'confirmado'} | umbral del radio: {umbral:.2f} radios terrestres")
display(pd.DataFrame(filas).T)
''',
)
