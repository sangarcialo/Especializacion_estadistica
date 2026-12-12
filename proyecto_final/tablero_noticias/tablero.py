"""Tablero del proyecto final: Noticias falsas.

Para verlo en tu computador:   streamlit run tablero.py
El tablero no descarga ni modela nada. Lee `datos_tablero.csv`, que guarda la última celda
del cuaderno p06_noticias_falsas.ipynb: una fila por noticia del archivo de prueba, con su
tema, su realidad (verdadera o falsa) y la probabilidad de ser falsa que le dio el modelo.
Aquí se aplica la regla de tres salidas con los umbrales y costos que escoja quien decide.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

TITULO = "Noticias falsas: ¿bloquear, etiquetar o verificar?"
PARA_QUIEN = "Para la jefa de verificación del medio. Datos: las 572 noticias del archivo de prueba."
DECISION = [
    "Qué recomiendo: aplicar el bosque aleatorio con tres salidas: etiquetar si p < 0,40, "
    "mandar al verificador si 0,40 ≤ p < 0,575 y bloquear si p ≥ 0,575.",
    "Por qué: le gana a la regla del largo (71,9 % contra 63,8 % de exactitud en prueba) "
    "y baja el costo de 500 a 128 por cada 100 noticias.",
    "Qué tan seguro estoy y qué lo cambiaría: moderadamente: en prueba el acierto cae de 80,4 % "
    "a 71,9 % y el 39,7 % iría al verificador; reentrenar con noticias recientes verificadas lo cambiaría.",
]
FUENTE = "Spanish Fake News Corpus, Posadas-Durán y colaboradores (CC BY 4.0). Elaboración propia."

st.set_page_config(page_title=TITULO, layout="wide")


@st.cache_data
def cargar():
    return pd.read_csv(Path(__file__).parent / "datos_tablero.csv")


datos = cargar()

st.title(TITULO)
st.caption(PARA_QUIEN)

# Barra lateral: lo que quien decide puede mover.
st.sidebar.header("La regla")
bajo, alto = st.sidebar.slider("Umbrales de probabilidad de ser falsa (bajo, alto)",
                               0.0, 1.0, (0.40, 0.575), step=0.025)
st.sidebar.caption(f"Etiquetar si p < {bajo:.3g} · verificar entre los dos · bloquear si p ≥ {alto:.3g}")
st.sidebar.header("Los costos")
costo_escapa = st.sidebar.number_input("Dejar pasar una falsa", 0, 50, 10)
costo_bloquea = st.sidebar.number_input("Bloquear una verdadera", 0, 50, 5)
costo_verifica = st.sidebar.number_input("Mandar una noticia a verificar", 0, 50, 1)
temas = sorted(datos["tema"].unique())
escogidos = st.sidebar.multiselect("Temas", temas, default=temas)

vista = datos[datos["tema"].isin(escogidos)].copy()
if vista.empty:
    st.warning("Con esas opciones no queda ninguna noticia. Escoge al menos un tema.")
    st.stop()

# La regla de tres salidas, igual que en la sección 4.1 del cuaderno.
vista["acción"] = "verificar"
vista.loc[vista["prob_falsa"] < bajo, "acción"] = "etiquetar"
vista.loc[vista["prob_falsa"] >= alto, "acción"] = "bloquear"

escapan = ((vista["acción"] == "etiquetar") & (vista["realidad"] == "falsa")).sum()
bloqueadas_mal = ((vista["acción"] == "bloquear") & (vista["realidad"] == "verdadera")).sum()
verificadas = (vista["acción"] == "verificar").sum()
costo = (costo_escapa * escapan + costo_bloquea * bloqueadas_mal + costo_verifica * verificadas) / len(vista) * 100

izquierda, centro, derecha = st.columns(3)
izquierda.metric("Costo por cada 100 noticias", f"{costo:.1f}".replace(".", ","))
centro.metric("Al verificador", f"{verificadas / len(vista) * 100:.1f} %".replace(".", ","),
              help="Con dos personas, el cupo sugerido es 30 %.")
derecha.metric("Falsas que se escapan", f"{escapan} de {(vista['realidad'] == 'falsa').sum()}")

st.subheader("Qué le pasa a cada noticia con esta regla")
tabla = pd.crosstab(vista["acción"], vista["realidad"]).reindex(["bloquear", "verificar", "etiquetar"], fill_value=0)
st.bar_chart(tabla)
st.dataframe(tabla)

st.subheader("La decisión en tres frases")
for frase in DECISION:
    st.markdown(f"- {frase}")

with st.expander("Ver las noticias"):
    st.dataframe(vista.sort_values("prob_falsa", ascending=False))

st.caption(f"Fuente: {FUENTE}")
