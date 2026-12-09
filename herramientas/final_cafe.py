"""Mundo 1 del proyecto final: El precio del café."""
from final_molde import del_enunciado

CAFE = dict(
    **del_enunciado(1),
    archivo="p01_el_precio_del_cafe",
    titulo="El precio del café",
    objetivo="Pronosticar un precio administrado que depende de otros dos precios, cruzar series de distinta frecuencia sin mirar el futuro y convertir el pronóstico en una decisión de vender o esperar.",
    enfoque="Series de tiempo, pronóstico a una semana.",
    fuente="El precio lo publica la [Federación Nacional de Cafeteros](https://federaciondecafeteros.org/wp/estadisticas-cafeteras/) en el Excel «Precios, área y producción de café». Ábrelo, lee la hoja «Indice» y la definición que trae cada hoja en sus primeras filas.",
    carga='''
cafe = descargar("cafe")                    # precio interno diario, hoja «1. Precio Interno Diario»
externo = descargar("cafe_externo")         # precio externo mensual, hoja «3. Precio Ex_Dock Mensual»
trm = descargar("trm")                      # el dólar, del mundo 2
print("Café:", cafe.shape, "| externo:", externo.shape, "| TRM:", trm.shape)
cafe.head(3)
''',
    vistazo_md="El precio interno viene en pesos por carga de 125 kg de café pergamino seco. Antes de modelar hay que ver qué días trae la serie, si hay fechas repetidas o huecos y cuántas veces el precio no cambia de un día al siguiente. Después se cruza con el dólar, que es diario, y con el precio externo, que es mensual.",
    vistazo='''
cafe["fecha"] = pd.to_datetime(cafe["fecha"])
print(f"Del {cafe['fecha'].min():%Y-%m-%d} al {cafe['fecha'].max():%Y-%m-%d}, {len(cafe)} filas")
print("Filas por día de la semana (0 es lunes):", cafe["fecha"].dt.day_of_week.value_counts().sort_index().to_dict())
salto = cafe["fecha"].diff().dt.days
print("Fechas repetidas:", cafe["fecha"].duplicated().sum(), "| huecos de más de un día:", (salto > 1).sum())
print(f"Días en que el precio es igual al del día anterior: {(cafe['precio_interno'].diff() == 0).mean():.0%}")
print("Precio de la almendra sana: datos del", cafe.loc[cafe["precio_almendra_sana"].notna(), "fecha"].min().date(),
      "al", cafe.loc[cafe["precio_almendra_sana"].notna(), "fecha"].max().date())

# Decisión de limpieza: si una fecha se repite, queda la última fila. La serie diaria se completa
# hacia adelante: un día sin dato conserva el precio del día anterior.
diario = (cafe.drop_duplicates("fecha", keep="last").set_index("fecha")["precio_interno"].astype(float)
          .asfreq("D").ffill())

# El dólar: la TRM se expande a días, como en el mundo 2.
trm["vigenciadesde"], trm["vigenciahasta"] = pd.to_datetime(trm["vigenciadesde"]), pd.to_datetime(trm["vigenciahasta"])
dolar = (trm.assign(fecha=[pd.date_range(d, h) for d, h in zip(trm["vigenciadesde"], trm["vigenciahasta"])])
            .explode("fecha").set_index("fecha")["valor"].astype(float))

# El precio externo es mensual: se compara con el promedio mensual del precio interno y de la TRM.
externo["mes"] = pd.PeriodIndex(externo["mes"], freq="M")
mensual = pd.DataFrame({"interno": diario.groupby(diario.index.to_period("M")).mean(),
                        "dolar": dolar.groupby(dolar.index.to_period("M")).mean()}).join(externo.set_index("mes")).dropna()
mensual["externo_en_pesos"] = mensual["precio_externo"] * mensual["dolar"]   # centavos de dólar por libra, por pesos por dólar
print("\\nCorrelación de los cambios mensuales en logaritmo (desde 2003):")
display(np.log(mensual[["interno", "dolar", "precio_externo", "externo_en_pesos"]]).diff().corr().round(2))

fig, (izq, der) = plt.subplots(1, 2, figsize=(14, 3.8))
(diario / 1000).plot(ax=izq, lw=0.7)
izq.set(title="Precio interno diario", xlabel="", ylabel="miles de pesos por carga")
semanal = diario.pct_change(7).dropna() * 100
der.hist(semanal, bins=100)
der.set(title="Cambio a siete días", xlabel="por ciento", ylabel="días")
plt.tight_layout(); plt.show()
''',
    base_md="La partición va en el orden del calendario y cada pronóstico se asigna al periodo de la fecha que pronostica: entrenamiento hasta 2018, validación de 2019 a 2022 y prueba de 2023 en adelante. «La próxima semana» es siete días del calendario después. La métrica es el error absoluto medio, en pesos por carga, y al lado va el error relativo medio, en por ciento, porque el precio se multiplicó varias veces desde 2003 y el error en pesos crece con él. Hay dos líneas base que no aprenden nada: «la próxima semana igual que hoy» y el promedio de los últimos siete días. Las dos se miden sobre los mismos pronósticos.",
    base='''
CORTES = {"entrenamiento": ("2003-01-01", "2018-12-31"), "validación": ("2019-01-01", "2022-12-31"),
          "prueba": ("2023-01-01", "2100-01-01")}
HORIZONTE = 7     # días del calendario

objetivo = diario.shift(-HORIZONTE)
fecha_objetivo = pd.Series(diario.index, index=diario.index).shift(-HORIZONTE)
pronosticos = {"igual que hoy": diario, "promedio de los últimos 7 días": diario.rolling(7).mean()}
comunes = objetivo.notna() & pronosticos["promedio de los últimos 7 días"].notna()

filas = {}
for periodo, (desde, hasta) in CORTES.items():
    dentro = fecha_objetivo.between(desde, hasta) & comunes
    for nombre, p in pronosticos.items():
        error = (objetivo[dentro] - p[dentro]).abs()
        filas.setdefault(periodo, {})[f"{nombre}, pesos"] = round(float(error.mean()))
        filas[periodo][f"{nombre}, %"] = round(float((error / objetivo[dentro]).mean() * 100), 2)
    filas[periodo]["pronósticos"] = int(dentro.sum())
print(f"Error a {HORIZONTE} días, en pesos por carga y en por ciento:")
display(pd.DataFrame(filas).T.astype({"pronósticos": int}))
''',
)
