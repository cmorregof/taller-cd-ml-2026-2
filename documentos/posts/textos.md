# Posts de LinkedIn del taller

Un post diario, en ciclos de dos en español y uno en inglés. Cada post sale de un cuaderno del curso. Las láminas las generan los guiones de `herramientas/posts/` y la portada sale de una foto de `fotos/` con `herramientas/posts/portada.py`. El PDF del carrusel queda en esta carpeta.

| Día | Post | Idioma | Carrusel | Estado |
|---|---|---|---|---|
| Sáb 21 nov, 8:00 | El IPC del sancocho | español | `../post_sancocho/carrusel_indice_del_sancocho.pdf` | publicado, con el texto anterior |
| Sáb 21 nov, 11:07 | Can you predict tomorrow's price of electricity? | inglés | `carousel_colombia_power_price.pdf` (6 láminas) | publicado |
| Dom 22 nov, 10:00 | ¿Quién se queda atrás en el ICFES? | español | `carrusel_la_brecha_del_icfes.pdf` (8 láminas, datos de 2022) | programado |

---

## Sáb 21 nov · El IPC del sancocho

Título del documento en LinkedIn: **El índice del sancocho**

El sancocho de Manizales subió menos que la comida durante doce años. La excepción fue 2022.

Con los precios mayoristas que el DANE publica en el SIPSA armé un índice con la lógica del IPC, pero con una sola canasta. Es un almuerzo de sancocho para seis, con arroz, banano y una ensalada de zanahoria, tomate y lechuga. Cada mes tomé la variedad más barata de cada ingrediente, porque así se compra en la galería. El espinazo es el único que no tiene reemplazo.

En enero de 2013, los ingredientes de ese almuerzo costaban 18.181 pesos en la central mayorista de Manizales. En diciembre de 2024 costaban 37.112, es decir, un 104 % más. En el mismo periodo, el IPC de alimentos de Manizales subió 137 % y el IPC total del país, 85 %.

El espinazo explica la mitad del aumento, porque es lo que más pesa en la olla. Aun así, en porcentaje subió menos que el resto de la receta, que aumentó 119,5 %.

En 2022 todo se aceleró. El sancocho subió 33 %, más que los alimentos de la ciudad (27 %) y que el IPC total (13 %). El espinazo subió 22 % ese año. En cambio, el kilo de plátano verde pasó de 1.183 a 2.804 pesos y el arroz subió 73 %.

Al armar el índice aparecieron meses sin precio, y la manera de rellenarlos cambia la conclusión. Para medir cuánto, borré a propósito el espinazo de 2022 y lo rellené de cuatro formas. Con el promedio histórico, la inflación del sancocho en 2022 baja de 33 % a 9 %, porque el relleno usa precios de toda la década. Con interpolación queda en 33 %.

Hoy abrimos con este ejercicio el Taller de Ciencia de Datos de la Especialización en Estadística de la Universidad Nacional, sede Manizales. El cuaderno, con el código y los datos: https://colab.research.google.com/github/cmorregof/taller-cd-ml-2026-2/blob/main/clases/01_formular/01c_el_ipc_del_sancocho.ipynb

¿Qué plato usarían para medir la inflación de su ciudad?

#CienciaDeDatos #Estadística #Inflación #Manizales #Colombia

Nota: el IPC de alimentos de Manizales tiene huecos en 2016, rellenos con la variación nacional (ver el cuaderno).

---

## Dom 22 nov · ¿Quién se queda atrás en el ICFES?

Título del documento en LinkedIn: **La brecha del ICFES en Caldas**

En los colegios rurales de Caldas, uno de cada tres estudiantes se queda atrás en el ICFES. En los urbanos, menos de uno de cada cinco.

Analicé los resultados de Saber 11 de 2022 que publica el ICFES en datos.gov.co para los 9.932 estudiantes de grado once de Caldas. Digo que un estudiante "se queda atrás" cuando su puntaje global es de 209 o menos, que es el 25 % más bajo del país. Calculé ese umbral con los resultados de todo Colombia, porque la tabla no trae el percentil. Antes hubo que limpiar una trampa: cada estudiante aparecía dos veces.

En la ciudad, la educación de la madre marca una distancia grande. Se queda atrás el 31,0 % de los hijos de madres que solo hicieron primaria o no estudiaron, y el 7,7 % de los hijos de madres profesionales. En el campo las dos cifras suben, al 36,0 % y al 16,5 %. Cuento como profesional a la madre que llegó a la universidad, terminara o no, o que hizo un posgrado.

Lo rural junta varias desventajas en el mismo estudiante. El 40,8 % de los estudiantes rurales tiene internet en casa, frente al 79,0 % de los urbanos. Además, el 49,0 % tiene una madre que estudió como mucho primaria, mientras que en la ciudad es el 21,1 %.

Primero hice el análisis con 2020 y apareció un dato llamativo. Ese año, en los colegios rurales, se quedaba atrás el 33,3 % de los hijos de madres profesionales, casi tanto como el resto. En 2022 esa cifra bajó a 16,5 %. No sé cuánto de la diferencia viene de la pandemia y cuánto del azar, porque son grupos de 72 y 97 estudiantes. Por eso no construí el post sobre ese dato.

Después le pedí a un modelo de aprendizaje automático que repartiera cupos de refuerzo para uno de cada cuatro estudiantes, solo con lo que se sabe al inscribirse. En colegios que no vio al entrenar, encontró al 52 % de los que iban a quedarse atrás. Un sorteo encuentra al 23 %, y repartir según la educación de la madre, al 36 %.

Al auditarlo por jornada vimos cómo los encontraba. En esos colegios de prueba, le dio cupo a todos los estudiantes de jornada nocturna o sabatina. En esas jornadas se queda atrás el 52,2 %, y la mediana de edad es 20 años, frente a 17 en la diurna. En la jornada diurna, en cambio, solo alcanzó al 35 % de quienes lo necesitaban. El modelo aprendió a reconocer la jornada, y la mayoría de los estudiantes diurnos que iban a quedarse atrás se quedó sin cupo.

Lo trabajamos en clase en la Especialización en Estadística de la Universidad Nacional, sede Manizales. El cuaderno, que reproduce cada cifra en Colab: https://colab.research.google.com/github/cmorregof/taller-cd-ml-2026-2/blob/main/posts/la_brecha_del_icfes_2022.ipynb

¿Cómo repartirían ustedes esos cupos?

#CienciaDeDatos #Educación #ICFES #Caldas #Colombia

Notas: los datos son el periodo 20224 de datos.gov.co `kgxf-xxbe` (cuaderno `posts/la_brecha_del_icfes_2022.ipynb`; láminas con `herramientas/posts/laminas_icfes_2022.py`). Las cifras de 2020 salen del cuaderno de clase (`rnvb-vnyh`, percentil del ICFES). El cuaderno de clase sigue con 2020. Se pidió acceso a DataIcfes el 21 de noviembre para comparar con 2024.

---

## Sáb 21 nov, 11:07 · Can you predict tomorrow's price of electricity?

Document title on LinkedIn: **Colombia's power price, 2023 to 2026**

Colombia's most expensive month for electricity came six months after its driest.

I took four years of hourly spot prices from Colombia's wholesale power market, published by the market operator XM, together with the daily level of the country's hydro reservoirs. The usual explanation is simple. When reservoirs drop, thermal plants switch on and the price goes up.

The data only partly agrees. In April 2024, reservoirs reached 31 %, their lowest monthly level in the period, and power averaged 749 pesos per kWh. In May, with reservoirs still at 38 %, the average fell to 292. The most expensive month came in October 2024, at 1,529 pesos, when reservoirs had recovered to 53 %. In September 2023, with reservoirs at 77 %, the price was already above 1,000.

Allowing for a lag of up to three months does not rescue the story. The monthly Spearman correlation between reservoir level and price stays between −0.15 and −0.21.

The price also has a daily rhythm. The median at 7 pm is 621 pesos, about twice the 304 at 3 am.

Before any model, the data needed one decision. XM settles each hour several times, and two settlements of the same day can differ by a factor of almost three. I kept the most recent numbered settlement.

Then I asked whether machine learning can forecast tomorrow's price. One day ahead, "same as today" misses by 12.5 % on average, and no model beat it on the validation period. A week ahead, the naive error rises to 27.3 %, and a random forest misses by 61.8 %.

My graduate students in Statistics at Universidad Nacional de Colombia, Manizales, work through the same problem in class. Code and data: https://github.com/cmorregof/taller-cd-ml-2026-2

If you work in energy, what moved the price in October 2024?

#DataScience #Forecasting #Energy #Colombia #MachineLearning

---

## Sáb 28 nov · ¿Quién pronostica mejor el dengue?

Título del documento en LinkedIn: **¿Quién pronostica mejor el dengue?**

Puse a competir un modelo de epidemias contra el aprendizaje automático para pronosticar el dengue de Bucaramanga. A dos semanas, ninguno le ganó con certeza a repetir el último dato.

Tomé las fichas de dengue que la Alcaldía de Bucaramanga publica en datos.gov.co y conté los casos por semana, de 2015 a 2025. En 2024 la ciudad tuvo cuatro de cada diez casos de esos once años, con un pico de 454 en una sola semana.

La pregunta fue sencilla: ¿cuántos casos habrá en dos semanas? Tres métodos la respondieron cada semana, con lo conocido hasta ese día. El primero repite el último dato. El segundo es aprendizaje automático, que busca patrones en las semanas anteriores. El tercero es un modelo SIR, tres ecuaciones diferenciales que describen cómo la gente se contagia, se recupera y deja de ser susceptible.

Los tres se equivocan casi lo mismo, por unos 21 casos por semana, cerca de uno de cada cinco. Medí la diferencia de cada modelo frente a repetir el último dato, con su margen de incertidumbre. Todos los márgenes incluyen el cero, así que la ventaja de cualquiera puede ser azar.

El mecanismo se nota en otra parte. Cuando la epidemia baja, los métodos sin mecanismo anuncian unos 13 casos de más, porque van detrás de la curva. El SIR casi no se pasa, porque sabe que una epidemia se agota.

El SIR entrega además números que se pueden leer. Al comienzo de 2024 los casos se duplicaban cada siete semanas. Si entre un caso y los que contagia pasan 16 días, como midió un estudio en Tailandia, cada cinco enfermos dejaban unos seis nuevos.

Ese último número depende de un supuesto. La curva de casos fija la velocidad de la epidemia, pero no dice cuánto dura el relevo entre un caso y el siguiente. Con 16 días, el R0 es 1,23. Cuando dejo que el modelo escoja solo, prefiere un relevo de 13 semanas, que no tiene sentido biológico, y el R0 sube a 2,6. El optimizador siempre devuelve un número, y hay que mirar la verosimilitud completa para saber si ese número significa algo.

Una salvedad. Usé la serie ya consolidada, y en tiempo real las últimas semanas llegan incompletas.

Sale del Taller de Ciencia de Datos de la Especialización en Estadística de la Universidad Nacional, sede Manizales. El cuaderno, con Runge-Kutta y máxima verosimilitud paso a paso: https://colab.research.google.com/github/cmorregof/taller-cd-ml-2026-2/blob/main/posts/a_proposito_de_un_modelo_de_matematica_aplicada.ipynb

Si trabajan en vigilancia en salud, ¿con cuántas semanas de anticipación les sirve un pronóstico?

#CienciaDeDatos #Epidemiología #Dengue #Estadística #Colombia

Notas: carrusel `carrusel_quien_pronostica_el_dengue.pdf` (8 láminas, `herramientas/posts/laminas_dengue.py`); cifras de `herramientas/posts/dengue/` y del cuaderno `posts/a_proposito_de_un_modelo_de_matematica_aplicada.ipynb`. El relevo de 15 a 17 días es de Aldstadt y colaboradores (2012), doi 10.1111/j.1365-3156.2012.03040.x.

---

## Mar 1 dic · ¿Quién pronostica mejor el dengue? (Caldas)

Título del documento en LinkedIn: **¿Quién pronostica mejor el dengue en Caldas?**

Repetí para todo Caldas la competencia que hice con el dengue de Bucaramanga, y esta vez con quince modelos de aprendizaje automático en lugar de tres. A dos semanas, ninguno le ganó a repetir el último dato.

Usé los conteos semanales que el Instituto Nacional de Salud publica en datos.gov.co, de 2007 a 2024. Son 11.020 casos en todo el departamento. En 2024 llegó uno de cada cuatro, aunque la semana más alta de la serie sigue siendo una de 2010.

La pregunta fue la misma: ¿cuántos casos habrá en dos semanas? La respondieron un método que repite el último dato, quince modelos de aprendizaje automático y un modelo SIR, que describe con ecuaciones diferenciales cómo la gente se contagia y se recupera. Cada uno pronosticó cada semana de 2023 y 2024 con lo conocido hasta ese día.

En esas semanas hubo unos 28 casos en promedio. Repetir el último dato falló por 7. El mejor de los quince, vecinos más cercanos, falló también por 7, y el SIR por 8. Medí la diferencia de cada uno frente a repetir el último dato, con su margen de incertidumbre. Ninguno quedó por debajo, y en seis modelos el margen completo quedó del lado del error.

Tener quince modelos tampoco ayudó a escoger. El orden que tuvieron en 2019 y 2020 no anticipó el orden de la prueba.

En Bucaramanga el SIR había empatado con el mejor. En Caldas quedó atrás, y la razón se ve en la curva. El 2024 de Caldas tuvo dos crestas y el SIR solo sabe dibujar una, así que entre las dos anunció un pico que no llegó. Un departamento suma municipios con epidemias distintas, y un solo SIR las trata como una.

El SIR conserva una ventaja. Cuando la epidemia bajó, todos anunciaron casos de más, y el SIR fue el que menos, con unos 7 por semana.

Sus parámetros también se leen. Al comienzo de 2024 los casos se duplicaban cada cinco semanas. Si entre un caso y los que contagia pasan 16 días, cada diez enfermos dejaban unos trece nuevos. Ese número depende del supuesto de los 16 días, porque la curva admite casi igual de bien un R0 de 1,03 o de 6,5.

Una salvedad. Usé la serie ya consolidada, y en tiempo real las últimas semanas llegan incompletas.

Sale del Taller de Ciencia de Datos de la Especialización en Estadística de la Universidad Nacional, sede Manizales. Código y datos: https://github.com/cmorregof/taller-cd-ml-2026-2

Si trabajan en vigilancia en salud en Caldas, ¿qué municipio miran primero cuando empieza a subir el dengue?

#CienciaDeDatos #Epidemiología #Dengue #Caldas #Estadística

Notas: carrusel `carrusel_dengue_caldas.pdf` (8 láminas, `herramientas/posts/laminas_dengue_caldas.py` y `portada.py dengue_caldas`); cifras de `herramientas/posts/dengue_caldas/` (`analisis.py`, `r0.py`). Fuente: conjuntos 4hyg-wa9d y wns8-p38i del INS en datos.gov.co.

---

## Por programar · Need a goal? Who do you sign? (Mundial de Qatar, en inglés)

Document title on LinkedIn: **Need a goal? Who do you sign?**

A team that struggles to create chances usually goes shopping for a scorer. I used the 2022 World Cup to ask whether that is the right player to look for.

I built an expected goals model on the 1,430 non-penalty shots of the tournament, from StatsBomb's open data. Then I split each player's chances in two: the ones a teammate set up with a key pass, and the ones that came with no pass before the shot.

Almost three in four shots started with a pass. The players with the most chances depended on it even more. Mbappé, Giroud, Lautaro Martínez and En-Nesyri were served about nine out of ten of theirs. Messi was the exception, with close to half of his chances coming without a key pass.

So I counted the other job. For each player I added the chances he created, either with a key pass or with a shot nobody set up for him. The top creator of the World Cup was Antoine Griezmann. He played in midfield, scored no goals, and created 3.3 expected goals, as much as Messi. Among defenders, the leaders were full-backs.

The finisher and the creator are rarely the same player. A team that creates little and signs a finisher still has nobody to feed him.

Then I looked at January 2023. Five Premier League teams in the bottom half for chance creation signed 32 players in that window. Nine had been at the World Cup. Six of those nine had played under 200 minutes in Qatar, so the tournament could say almost nothing about them.

Some caveats. This does not say those signings were bad. Seven matches are far too few to judge a player, and my definition of creating stops at the last pass. The numbers are enough to show two different jobs and too small to rank anyone.

The idea comes from Ian Graham's "How to Win the Premier League", which my graduate students in Statistics read alongside the notebook. Code and data: https://github.com/cmorregof/taller-cd-ml-2026-2

If you work in recruitment, how do you tell a creator from a player who was simply well served?

Este trabajo sale del Taller de Ciencia de Datos de la Especialización en Estadística de la Universidad Nacional de Colombia, sede Manizales. El cuaderno está en español.

#FootballAnalytics #ExpectedGoals #DataScience #Recruitment #StatsBomb

Notas: carrusel `carousel_who_to_sign.pdf` (8 láminas, `herramientas/posts/laminas_qatar_en.py` y `portada.py qatar_en`); versión en español en `carrusel_a_quien_fichar.pdf`. Cifras de `herramientas/posts/qatar/ocasiones.py` y `documentos/posts/qatar/jugadores.csv`. Fichajes en `documentos/posts/qatar/fichajes_enero_2023_premier.csv`. POR VERIFICAR antes de publicar: el puesto de los cinco equipos en creación de ocasiones (sumas sobre FBref hechas por un agente) y la lista de fichajes (leída en premierleague.com por un agente).
