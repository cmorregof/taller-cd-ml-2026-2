# Métodos Numéricos

Material de Métodos Numéricos (Universidad Nacional de Colombia, Sede Manizales) que comparte datos con el taller.

| Cuaderno | Qué hace | Abrir |
|---|---|---|
| [El dengue de tu departamento, con RK4 y máxima verosimilitud](sir_dengue_por_departamento.ipynb) | Ajusta un SIR a la ola de dengue más grande del departamento que escojas. Se cambia solo la celda 1. | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cmorregof/taller-cd-ml-2026-2/blob/main/cursos/metodos_numericos/sir_dengue_por_departamento.ipynb) |

## Los datos

El cuaderno lee [`datos/dengue_semanal_departamentos.csv`](../../datos/dengue_semanal_departamentos.csv): casos semanales de dengue y dengue grave por departamento de ocurrencia, de 2007 a 2024. Lo arma [`herramientas/construir_dengue_departamentos.py`](../../herramientas/construir_dengue_departamentos.py) a partir de dos conjuntos del Instituto Nacional de Salud en datos.gov.co:

- [Datos de Vigilancia en Salud Pública de Colombia](https://www.datos.gov.co/d/4hyg-wa9d), 2007 a 2021, licencia CC BY-SA 4.0.
- [SIVIGILA](https://www.datos.gov.co/d/wns8-p38i), 2022 a 2024, licencia CC BY 4.0.

Por la licencia del primero, el CSV se publica bajo CC BY-SA 4.0.

El cuaderno se genera con [`herramientas/construir_cuaderno_sir_departamentos.py`](../../herramientas/construir_cuaderno_sir_departamentos.py). Para cambiarlo, se edita ese script y se vuelve a correr.
