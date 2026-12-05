"""Mundo 2 del proyecto final: El dólar."""
from final_molde import del_enunciado

DOLAR = dict(
    **del_enunciado(2),
    archivo="p02_el_dolar",
    titulo="El dólar",
    objetivo="Pronosticar una serie de tiempo sin mirar el futuro y medir con franqueza cuánto le gana un modelo al pronóstico ingenuo.",
    enfoque="Series de tiempo, pronóstico a un día y a tres meses.",
    fuente="La TRM la certifica la Superintendencia Financiera y se publica en el portal de datos abiertos del Estado, en el [conjunto 32sa-8pi3](https://www.datos.gov.co/d/32sa-8pi3). Lee la descripción del conjunto y mira sus cuatro columnas.",
    carga='''
trm = descargar("trm")
print("Filas:", len(trm), "| columnas:", list(trm.columns))
display(trm.head(3))
trm.tail(3)
''',
    vistazo_md="Cada fila de la tabla es un intervalo de vigencia: la tasa que rige desde `vigenciadesde` hasta `vigenciahasta`. La celda comprueba que los intervalos no dejan huecos ni se pisan, y después expande la tabla a una serie con un valor por día del calendario.",
    vistazo='''
trm["vigenciadesde"] = pd.to_datetime(trm["vigenciadesde"])
trm["vigenciahasta"] = pd.to_datetime(trm["vigenciahasta"])
duracion = (trm["vigenciahasta"] - trm["vigenciadesde"]).dt.days + 1
print("Días que dura cada intervalo:")
print(duracion.value_counts().sort_index().to_string())

# Cada intervalo debe empezar el día siguiente al fin del anterior.
salto = (trm["vigenciadesde"].shift(-1) - trm["vigenciahasta"]).dt.days.dropna()
print(f"\\nIntervalos que no empalman con el siguiente: {(salto != 1).sum()}")

# La expansión: cada intervalo se repite en todos los días que cubre.
diaria = (trm.assign(fecha=[pd.date_range(d, h) for d, h in zip(trm["vigenciadesde"], trm["vigenciahasta"])])
             .explode("fecha").set_index("fecha")["valor"].astype(float))
print(f"Serie diaria: {len(diaria)} días, del {diaria.index.min():%Y-%m-%d} al {diaria.index.max():%Y-%m-%d}.")
print(f"Fechas repetidas: {diaria.index.duplicated().sum()}")

fig, (izq, der) = plt.subplots(1, 2, figsize=(13, 3.6))
diaria.plot(ax=izq, lw=0.8)
izq.set(title="TRM diaria", xlabel="", ylabel="pesos por dólar")
cambio = trm["valor"].pct_change() * 100
der.hist(cambio.dropna(), bins=120, range=(-4, 4))
der.set(title="Cambio de un intervalo al siguiente", xlabel="por ciento", ylabel="intervalos")
print(f"Cambios de más de 4 % en valor absoluto, fuera de la gráfica: {(cambio.abs() > 4).sum()} (el mayor: {cambio.abs().max():.1f} %)")
plt.tight_layout(); plt.show()
''',
    base_md="En una serie de tiempo la partición va en el orden del calendario: se entrena con el pasado, se escoge con lo que sigue y se prueba con lo más reciente. Aquí el entrenamiento llega hasta 2019, la validación cubre 2020 a 2022 y la prueba va de 2023 en adelante. Cada pronóstico se asigna al periodo de la fecha que pronostica. La métrica es el error absoluto medio, en pesos, y al lado va el error relativo medio, en por ciento. El error en pesos crece con el nivel de la tasa, que pasó de unos 640 pesos en 1991 a más de 3.500, así que entre periodos se compara el error relativo. Hay dos líneas base y ninguna aprende nada: «igual que hoy», que a un día es «mañana igual que hoy», y el promedio de los últimos 20 datos de la serie: 20 tasas publicadas a un día y 20 días del calendario a tres meses. Las dos se miden sobre los mismos pronósticos. A un día, el pronóstico va de una tasa publicada a la siguiente, porque la tasa que se certifica el viernes rige del sábado al lunes, y en la serie diaria esas repeticiones regalarían aciertos. A tres meses, va de un día del calendario al que está 91 días después.",
    base='''
CORTES = {"entrenamiento": ("1991-12-02", "2019-12-31"), "validación": ("2020-01-01", "2022-12-31"),
          "prueba": ("2023-01-01", "2100-01-01")}

def tabla_de_errores(serie, pasos):
    """Error absoluto medio (pesos) y relativo medio (%) de las dos líneas base, `pasos` posiciones adelante."""
    objetivo = serie.shift(-pasos)
    fecha_objetivo = pd.Series(serie.index, index=serie.index).shift(-pasos)
    pronosticos = {"igual que hoy": serie, "promedio de los últimos 20 datos": serie.rolling(20).mean()}
    comunes = objetivo.notna() & pronosticos["promedio de los últimos 20 datos"].notna()   # los mismos pronósticos para las dos
    filas = {}
    for periodo, (desde, hasta) in CORTES.items():
        dentro = fecha_objetivo.between(desde, hasta) & comunes
        for nombre, p in pronosticos.items():
            error = (objetivo[dentro] - p[dentro]).abs()
            filas.setdefault(periodo, {})[f"{nombre}, pesos"] = float(error.mean())
            filas[periodo][f"{nombre}, %"] = float((error / objetivo[dentro]).mean() * 100)
        filas[periodo]["pronósticos"] = int(dentro.sum())
    return pd.DataFrame(filas).T.astype({"pronósticos": int})

publicada = trm.set_index("vigenciadesde")["valor"].astype(float)     # una tasa por publicación
print("A un día (de una tasa publicada a la siguiente):")
display(tabla_de_errores(publicada, 1).round(2))
print("A tres meses (91 días del calendario):")
display(tabla_de_errores(diaria, 91).round(2))
''',
)
