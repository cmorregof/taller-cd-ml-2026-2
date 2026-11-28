# La anatomía de un Scudetto

Una guía sobre cómo se gana un Scudetto. Incluye, como segundo proyecto, cómo ganar la Champions.

Carpeta de trabajo de dos proyectos que nacen del cuaderno `clases/04_desbalance/04a_el_mundial_de_qatar.ipynb` y del libro de Ian Graham, *How to Win the Premier League*. Vive aquí por ahora. Cuando tome forma pasa a un repositorio propio.

Estado al 28 de noviembre de 2026: no hay datos descargados ni código. Este archivo registra las decisiones y lo que ya se comprobó.

## Decisiones de Carlos (28 de noviembre de 2026)

1. Fuentes. «Te autorizo a leer cada fuente que necesites con el navegador integrado». «Usemos cualquier fuente, no solo Understat».
2. Enfoque del primer proyecto. «Quiero hacer cómo una guía de cómo ganar la Serie A». Los fichajes del Milan actual quedan como caso dentro de la guía. Título definitivo: «La anatomía de un Scudetto», con el subtítulo «Una guía sobre cómo se gana un Scudetto». «Cómo despertar a un gigante dormido» queda disponible como titular del post sobre el Milan.
3. Datos de la Champions. «Nos toca encontrar eso».
4. Bibliografía del RAG. Un agente busca la lista y Carlos descarga los textos.
5. Lugar. «Nuevo repo, pero por ahora crea una subcarpeta en taller-cd para trabajar allí».

## Lo que ya se comprobó

StatsBomb Open Data (`statsbomb/open-data`, consulta a `data/competitions.json` y a cada archivo de `data/matches/`):

| Competición | Lo que hay |
|---|---|
| Serie A 2015/2016 | 380 partidos, 20 equipos |
| Premier League 2015/2016 | 380 partidos, 20 equipos |
| La Liga 2015/2016 | 380 partidos, 20 equipos |
| Ligue 1 2015/2016 | 377 partidos, 20 equipos |
| Bundesliga 2015/2016 | 34 partidos de 306. Incompleta. |
| Champions League | 18 temporadas con un partido cada una. Diecisiete finales y un partido de primera ronda de 1999/2000. |

Otras fuentes:

- FBref retiró sus estadísticas avanzadas el 20 de enero de 2026. Sus condiciones de uso vetan el acceso automatizado sin permiso.
- Understat mostraba el aviso «We will come back soon» el 28 de noviembre de 2026 a las 12:00, hora de Colombia. No se pudieron leer sus condiciones de uso ni sus datos. Por confirmar.

## Por decidir

- La pregunta exacta de la guía de la Serie A y cuántas temporadas cubre.
- La fuente de datos recientes, con sus condiciones de uso leídas.
- La regla de recomendación de jugadores. Se escribe y se guarda con commit antes de mirar nombres.
- Los datos de la Champions.

## Reglas

Las del encargo `claude/encargo-milan-y-champions.md` del proyecto. Las que más pesan aquí son tres. Solo datos reales. Cada cifra sale de código y queda en un archivo. Ninguna descarga de un sitio antes de leer sus condiciones de uso.
