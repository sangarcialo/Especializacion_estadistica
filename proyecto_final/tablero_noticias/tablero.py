"""Tablero del proyecto final: Noticias falsas.

Dos fases:
  1. Explorar (descriptiva): cómo se comportan las palabras en noticias verdaderas y falsas.
  2. Clasificar (predictiva): el modelo del cuaderno clasifica una noticia nueva y muestra por qué.

Para verlo en tu computador:   streamlit run tablero.py
Lee datos/corpus.csv.gz, que guarda la última celda del cuaderno p06_noticias_falsas.ipynb, y vuelve
a entrenar el mismo modelo con el mismo código (motor.py). No necesita nada más.
"""
import html
import importlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import motor

# Streamlit vuelve a correr este archivo en cada clic, pero Python no vuelve a importar motor.py:
# tras subir un cambio a GitHub, el servidor seguiría usando la versión vieja. Se recarga siempre (es rápido).
importlib.reload(motor)

AQUI = Path(__file__).parent
VERDADERA, FALSA, VERIFICAR, GRIS, TINTA = "#1F6F8B", "#C8102E", "#E09F3E", "#8A939E", "#1F2328"
COLOR_CLASE = {"verdadera": VERDADERA, "falsa": FALSA}
COLOR_ACCION = {"etiquetar": VERDADERA, "verificar": VERIFICAR, "bloquear": FALSA}
ESCALA_CONNOTACION = [[0, VERDADERA], [0.5, "#E6E8EB"], [1, FALSA]]
NOMBRE_ESPECIAL = {"numtoken": "[cifras]", "urltoken": "[enlaces]"}
REPO = "https://github.com/sangarcialo/Especializacion_estadistica"
POR_QUE_NO_BETO = """
En el cuaderno también se probó **BETO**, un modelo de lenguaje (BERT) entrenado con unos 3.000 millones de palabras en español,
ajustado con las noticias de entrenamiento (transfer learning).

| Modelo | Desarrollo | Prueba (otra época) |
|---|---|---|
| Bosque aleatorio (este tablero) | 80,4 % | **71,9 %** |
| BETO, ajuste fino | 86,3 % | 64,0 % |

- **Generaliza peor.** Gana en desarrollo, que es de la misma época que el entrenamiento, pero en prueba (2020-2021, con covid) queda casi
  8 puntos abajo (McNemar p = 0,003): dice «falsa» al 66 % de las noticias. Este tablero clasifica noticias de hoy, así que importa
  la prueba.
- **No se explica palabra por palabra.** La lectura animada y la cascada descomponen exactamente la probabilidad del bosque; BERT no tiene
  una descomposición así de directa.
- **Es pesado.** BETO ocupa unos 440 MB y necesita PyTorch: en Streamlit Cloud gratuito tardaría en arrancar y la memoria quedaría justa.
- **La regla de decisión** (umbrales 0,40 y 0,575) se calibró con las probabilidades del bosque.
"""

st.set_page_config(page_title="Noticias falsas: explorar y clasificar", layout="wide")
st.markdown("""
<style>
.sello {display:inline-block; border:4px solid; border-radius:10px; padding:6px 22px; font-weight:800;
        font-size:2.1rem; letter-spacing:.18em; transform:rotate(-4deg); background:#fff;}
.nota {background:#F3F5F7; border-radius:10px; padding:12px 16px; margin:4px 0 12px 0;}
.texto-resaltado {line-height:2.0; font-size:0.98rem; background:#fff; border:1px solid #E6E8EB;
                  border-radius:10px; padding:16px 18px; max-height:520px; overflow-y:auto;}
mark {background:#FCE3A6; padding:0 2px; border-radius:3px;}
</style>""", unsafe_allow_html=True)


def coma(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def bonita(palabra):
    return NOMBRE_ESPECIAL.get(palabra, palabra)


def estilo_figura(fig, alto=460):
    fig.update_layout(template="plotly_white", height=alto, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(color=TINTA), legend_title_text="", separators=",.")
    fig.update_xaxes(tickfont=dict(color=TINTA), title_font=dict(color=TINTA))
    fig.update_yaxes(tickfont=dict(color=TINTA), title_font=dict(color=TINTA))
    return fig


# ================================================================== datos y modelo (en caché)
@st.cache_resource(show_spinner="Cargando el corpus…")
def corpus():
    return motor.cargar_corpus(AQUI / "datos" / "corpus.csv.gz")


@st.cache_resource(show_spinner="Entrenando el bosque aleatorio (unos segundos, solo la primera vez)…")
def modelo():
    return motor.entrenar(corpus())


@st.cache_resource(show_spinner="Construyendo el espacio de palabras…")
def descripcion():
    return motor.describir(corpus())


@st.cache_data(show_spinner=False)
def connotacion(archivos, temas):
    c = corpus()
    mask = c["particion"].isin(archivos) & c["tema"].isin(temas)
    tabla = motor.connotacion(descripcion()["C"], mask.values, c["falsa"].values)
    tabla["palabra"] = descripcion()["vocab"]
    return tabla


@st.cache_data(show_spinner="Proyectando…")
def proyeccion_palabras(indices, dims, metodo):
    return motor.proyectar_palabras(descripcion()["vec_palabras"], list(indices), dims, metodo)


@st.cache_data(show_spinner="Ajustando el plano…")
def espacio(ejes, dims):
    c = corpus()
    return motor.espacio_noticias(descripcion()["vec_noticias"], c["falsa"].values,
                                  (c["particion"] == "entrenamiento").values, ejes, dims)


@st.cache_data(show_spinner=False)
def nube(frecuencias, color):
    from wordcloud import WordCloud
    import colorsys
    r, g, b = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    rng = np.random.default_rng(7)

    def tono(*_, **__):
        rr, gg, bb = colorsys.hls_to_rgb(h, float(np.clip(l + rng.uniform(-0.18, 0.12), 0.15, 0.6)), s)
        return f"rgb({int(rr * 255)},{int(gg * 255)},{int(bb * 255)})"
    from matplotlib import font_manager
    letra = font_manager.findfont("DejaVu Sans")
    nube = WordCloud(font_path=letra, width=900, height=520, background_color="white", prefer_horizontal=0.92, max_words=len(frecuencias),
                     color_func=tono, random_state=7, margin=4).generate_from_frequencies(dict(frecuencias))
    return nube.to_array()


@st.cache_data(show_spinner=False)
def clasificar(texto, del_corpus):
    return motor.clasificar(modelo(), texto, del_corpus)


@st.cache_data(show_spinner="Leyendo la página…", ttl=3600)
def leer_url(url):
    return motor.leer_url(url)


def lectura_animada(texto, del_corpus, r):
    """Probabilidad acumulada a medida que aparecen las palabras del texto, como animación de Plotly."""
    aportes = r["aportes"]
    presentes = aportes[aportes["en_el_texto"]].set_index("palabra")["aporte"]
    ausentes = aportes.loc[~aportes["en_el_texto"], "aporte"].sum()
    pasos, vistas, pos = [], set(), 0
    for trozo in texto.split():
        pos += 1
        for clave in motor.limpiar(trozo if del_corpus else motor.como_el_corpus(trozo)).split():
            if clave in presentes.index and clave not in vistas:
                vistas.add(clave)
                visible = bonita(clave) if clave in NOMBRE_ESPECIAL else (trozo.strip(".,;:\"“”«»()¿?¡!'…-") or clave)
                pasos.append((pos, visible, presentes[clave]))
    sin_ubicar = presentes[~presentes.index.isin(vistas)].sum()      # por si alguna palabra no se ubicó (no debería)
    fin = pos + max(3, int(pos * 0.05))
    x = [0] + [s[0] for s in pasos] + [fin]
    etiquetas = ["punto de partida"] + [s[1] for s in pasos] + ["lo que no dice"]
    deltas = [r["inicio"]] + [s[2] for s in pasos] + [ausentes + sin_ubicar]
    y = np.cumsum(deltas) * 100
    n = len(x)

    def zona(v):
        return VERDADERA if v < motor.UMBRAL_BAJO * 100 else VERIFICAR if v < motor.UMBRAL_ALTO * 100 else FALSA

    def rotulo(i):
        if i == 0:
            return f"<b>punto de partida: {coma(y[0])} %</b>"
        signo = "+" if deltas[i] >= 0 else "−"
        return f"<b>«{etiquetas[i]}»</b> {signo}{coma(abs(deltas[i]) * 100, 2)} → <b>{coma(y[i])} %</b>"

    def texto_punto(i):
        lado = "top right" if x[i] < 0.6 * fin else "top left"
        return dict(x=[x[i]], y=[y[i]], text=[rotulo(i)], textposition=lado, textfont=dict(size=14, color=TINTA))

    datos = np.column_stack([etiquetas, np.round(np.array(deltas) * 100, 2)])
    lo = max(0, min(y.min(), 40) - 6)
    hi = min(100, max(y.max(), 57.5) + 6)
    bandas = [("ETIQUETAR", lo, 40, (31, 111, 139), VERDADERA), ("VERIFICAR", 40, 57.5, (224, 159, 62), "#B8741A"),
              ("BLOQUEAR", 57.5, hi, (200, 16, 46), FALSA)]

    def activa(v):
        return 0 if v < 40 else 1 if v < 57.5 else 2

    def fondo(i):
        """Las tres franjas; la de la decisión parcial se enciende."""
        a = activa(y[i])
        formas = [dict(type="rect", xref="paper", x0=0, x1=1, yref="y", y0=y0, y1=y1, layer="below", line_width=0,
                       fillcolor=f"rgba({r_},{g_},{b_},{0.42 if k == a else 0.07})")
                  for k, (_, y0, y1, (r_, g_, b_), _) in enumerate(bandas)]
        formas += [dict(type="line", xref="paper", x0=0, x1=1, yref="y", y0=u, y1=u, line=dict(color="#9AA3AE", width=1, dash="dot"))
                   for u in (40, 57.5)]
        return formas

    def notas(i):
        """Nombres de las franjas (la activa en negrita) y la tarjeta con el resultado parcial."""
        a = activa(y[i])
        nombres = [dict(text=f"<b>{nombre}</b>" if k == a else nombre.lower(), x=1.01, xref="paper", y=(y0 + y1) / 2, yref="y",
                        showarrow=False, xanchor="left", font=dict(size=14 if k == a else 11, color=color if k == a else "#9AA3AE"))
                   for k, (nombre, y0, y1, _, color) in enumerate(bandas)]
        progreso = "antes de leer" if i == 0 else ("después de leer todo" if i == n - 1 else f"palabra {x[i]} de {pos}")
        tarjeta = dict(text=f"<b>{bandas[a][0]}</b>   {coma(y[i])} %   <span style='font-size:13px'>· {progreso}</span>",
                       x=0, xref="paper", y=1.04, yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
                       font=dict(size=22, color="white"), bgcolor=bandas[a][4] if a != 1 else VERIFICAR, borderpad=10,
                       bordercolor="white", borderwidth=0)
        return nombres + [tarjeta]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="rgba(31,35,40,0.18)", width=2, shape="hv"),
                             hoverinfo="skip", showlegend=False))                                     # el camino completo, tenue
    fig.add_trace(go.Scatter(x=x[:1], y=y[:1], mode="lines", line=dict(color=TINTA, width=3, shape="hv"),
                             customdata=datos[:1], showlegend=False,
                             hovertemplate="%{customdata[0]}<br>aporte %{customdata[1]} puntos<br>probabilidad %{y:.1f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=x[:1], y=y[:1], mode="markers", marker=dict(size=18, color=zona(y[0]), line=dict(width=3, color="white")),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(mode="text", hoverinfo="skip", showlegend=False, cliponaxis=False, **texto_punto(0)))
    cuadros = sorted(set(np.linspace(1, n, min(n, 110)).round().astype(int)))
    fig.frames = [go.Frame(name=str(k), traces=[1, 2, 3],
                           data=[go.Scatter(x=x[:k], y=y[:k], customdata=datos[:k]),
                                 go.Scatter(x=[x[k - 1]], y=[y[k - 1]], marker=dict(color=zona(y[k - 1]))),
                                 go.Scatter(**texto_punto(k - 1))],
                           layout=go.Layout(shapes=fondo(k - 1), annotations=notas(k - 1))) for k in cuadros]
    reproducir = dict(frame=dict(duration=160, redraw=True), fromcurrent=True, transition=dict(duration=0))
    fig.update_layout(
        shapes=fondo(0), annotations=notas(0), xaxis=dict(title="posición en el texto (palabra n.º)", range=[-2, fin + 2]),
        yaxis=dict(title="probabilidad de ser falsa (%)", range=[lo, hi]),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.2, xanchor="left", yanchor="top", showactive=False,
                          buttons=[dict(label="▶ Leer", method="animate", args=[None, reproducir]),
                                   dict(label="❚❚ Pausa", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=True), mode="immediate")])])],
        sliders=[dict(active=0, x=0.17, y=-0.17, len=0.83, xanchor="left", yanchor="top", ticklen=0,
                      font=dict(size=1, color="rgba(0,0,0,0)"), currentvalue=dict(visible=False),
                      steps=[dict(method="animate", label=str(k),
                                  args=[[str(k)], dict(frame=dict(duration=0, redraw=True), mode="immediate")]) for k in cuadros])])
    fig = estilo_figura(fig, 560)
    fig.update_layout(margin=dict(l=10, r=95, t=80, b=110))
    return fig


# ================================================================== barra lateral
st.sidebar.title("Noticias falsas")
st.sidebar.caption("Spanish Fake News Corpus · 1.539 noticias en español")
fase = st.sidebar.radio("Fase", ["1 · Explorar las palabras", "2 · Clasificar una noticia", "Sobre el proyecto"])

c = corpus()
if fase.startswith("1"):
    st.sidebar.markdown("---")
    st.sidebar.subheader("Noticias a explorar")
    archivos = st.sidebar.multiselect("Archivo", ["entrenamiento", "desarrollo", "prueba"],
                                      default=["entrenamiento", "desarrollo", "prueba"])
    todos_temas = sorted(c["tema"].unique())
    temas = st.sidebar.multiselect("Tema", todos_temas, default=todos_temas)
    if not archivos or not temas:
        st.warning("Escoge al menos un archivo y un tema en la barra lateral.")
        st.stop()
    sub = c[c["particion"].isin(archivos) & c["tema"].isin(temas)]
    st.sidebar.caption(f"{len(sub)} noticias: {(sub['falsa'] == 0).sum()} verdaderas y {(sub['falsa'] == 1).sum()} falsas.")

# ================================================================== FASE 1
if fase.startswith("1"):
    st.title("¿Cómo escriben las noticias falsas?")
    st.markdown("Antes de predecir, miremos las palabras: cuáles abundan en cada clase, cuáles delatan a una noticia "
                "falsa y cómo se agrupan cuando las ponemos en un mapa.")
    con = connotacion(tuple(archivos), tuple(temas))
    d = descripcion()
    t1, t2, t3, t4, t5, t6 = st.tabs(["Nubes de palabras", "Connotación", "Mapa de palabras", "Explora una palabra",
                                      "Mapa de noticias", "Estilo"])

    # ------------------------------------------------------------ nubes
    with t1:
        izq, der = st.columns([3, 1])
        with der:
            medida = st.radio("Tamaño de cada palabra", ["Qué tan propia es de la clase", "Cuántas veces aparece"])
            cuantas = st.slider("Palabras por nube", 30, 200, 90, step=10)
            quitar_cifras = st.checkbox("Ocultar [cifras] y [enlaces]", value=False)
        tabla = con[con["total"] > 0].copy()
        if quitar_cifras:
            tabla = tabla[~tabla["palabra"].isin(NOMBRE_ESPECIAL)]
        tabla["palabra"] = tabla["palabra"].map(bonita)
        if medida.startswith("Qué"):
            f_falsa = tabla[tabla["z"] > 0].nlargest(cuantas, "z").set_index("palabra")["z"]
            f_verd = tabla[tabla["z"] < 0].nsmallest(cuantas, "z").set_index("palabra")["z"].abs()
            explicacion = ("El tamaño es el puntaje z del log-odds: qué tanto más aparece la palabra en una clase que en la otra, "
                           "descontando el azar. Las palabras comunes a ambas clases desaparecen.")
        else:
            f_falsa = tabla.nlargest(cuantas, "en_falsas").set_index("palabra")["en_falsas"]
            f_verd = tabla.nlargest(cuantas, "en_verdaderas").set_index("palabra")["en_verdaderas"]
            explicacion = ("El tamaño es el número de veces que aparece la palabra. Muchas son las mismas en ambas nubes: "
                           "la frecuencia sola no distingue. Cambia a «Qué tan propia es de la clase».")
        with izq:
            a, b = st.columns(2)
            a.markdown(f"<h3 style='color:{VERDADERA};margin-bottom:0'>Verdaderas</h3>", unsafe_allow_html=True)
            if len(f_verd):
                a.image(nube(tuple(f_verd.items()), VERDADERA), width="stretch")
            b.markdown(f"<h3 style='color:{FALSA};margin-bottom:0'>Falsas</h3>", unsafe_allow_html=True)
            if len(f_falsa):
                b.image(nube(tuple(f_falsa.items()), FALSA), width="stretch")
        st.markdown(f"<div class='nota'>{explicacion}</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------ connotación
    with t2:
        st.markdown("Cada palabra tiene una **connotación**: hacia noticia verdadera (azul) o hacia falsa (rojo).")
        a, b = st.columns([1, 1])
        medida = a.radio("Cómo se mide", ["Diferencia estadística (z del log-odds)", "Peso en el modelo lineal (regresión logística)"],
                         help="El log-odds es puramente descriptivo y depende de las noticias que escojas en la barra lateral. "
                              "El peso de la regresión logística es lo que aprendió un modelo entrenado con el archivo de entrenamiento.")
        n = b.slider("Palabras por lado", 5, 30, 15)
        if medida.startswith("Diferencia"):
            tabla = con[con["total"] >= 5][["palabra", "z", "total"]].rename(columns={"z": "valor"})
            eje = "z del log-odds (− verdadera · + falsa)"
        else:
            pesos = modelo()["pesos_logistica"]
            tabla = pd.DataFrame({"palabra": pesos.index, "valor": pesos.values})
            tabla = tabla.merge(con[["palabra", "total"]], on="palabra", how="left").fillna({"total": 1})
            eje = "coeficiente de la regresión logística (− verdadera · + falsa)"
        tabla["etiqueta"] = tabla["palabra"].map(bonita)
        extremos = pd.concat([tabla.nsmallest(n, "valor"), tabla.nlargest(n, "valor").iloc[::-1]])
        barras = go.Figure(go.Bar(x=extremos["valor"], y=extremos["etiqueta"], orientation="h",
                                  marker_color=[FALSA if v > 0 else VERDADERA for v in extremos["valor"]],
                                  hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        barras.update_layout(title="Las palabras con connotación más fuerte", xaxis_title=eje,
                             yaxis=dict(autorange="reversed", tickfont=dict(size=11)))
        if medida.startswith("Diferencia"):
            for v in (-1.96, 1.96):
                barras.add_vline(x=v, line_dash="dot", line_color=GRIS)
        st.plotly_chart(estilo_figura(barras, 26 * 2 * n + 120), width="stretch")

        st.markdown("#### Frecuencia contra connotación")
        resaltar = st.text_input("Resalta palabras (separadas por coma)", "sera, aseguro, gobierno, covid, pues")
        buscadas = [motor.limpiar(p) for p in resaltar.split(",") if p.strip()]
        dispersion = tabla[(tabla["total"] >= 3) & ~tabla["palabra"].isin(NOMBRE_ESPECIAL)].copy()
        dispersion["frecuencia"] = dispersion["total"]
        lim = float(np.quantile(dispersion["valor"].abs(), 0.99))
        fig = px.scatter(dispersion, x="frecuencia", y="valor", color="valor", color_continuous_scale=ESCALA_CONNOTACION,
                         range_color=(-lim, lim), log_x=True, hover_name="etiqueta", opacity=0.55,
                         labels={"valor": "connotación", "frecuencia": "veces que aparece (escala log)"})
        marcadas = pd.concat([dispersion.nlargest(8, "valor"), dispersion.nsmallest(8, "valor"),
                              dispersion[dispersion["palabra"].isin(buscadas)]]).drop_duplicates("palabra")
        fig.add_trace(go.Scatter(x=marcadas["frecuencia"], y=marcadas["valor"], mode="markers+text", text=marcadas["etiqueta"],
                                 textposition="top center", marker=dict(size=10, color="rgba(0,0,0,0)", line=dict(width=1.5, color=TINTA)),
                                 hoverinfo="skip", showlegend=False))
        fig.add_hline(y=0, line_color=GRIS)
        alto_y = float(np.quantile(dispersion["valor"].abs(), 0.999)) * 1.15
        fig.update_layout(coloraxis_showscale=False, yaxis_title=eje, yaxis_range=[-alto_y, alto_y])
        st.plotly_chart(estilo_figura(fig, 520), width="stretch")
        st.markdown("<div class='nota'>Arriba a la derecha: palabras frecuentes que delatan noticias falsas. Abajo a la derecha: "
                    "palabras frecuentes de noticias verdaderas. Las del centro (connotación cerca de cero) aparecen igual en las dos. "
                    "En el z del log-odds, más allá de ±1,96 la diferencia es significativa al 5 %. [cifras] no aparece aquí: "
                    "su connotación hacia verdadera es tan fuerte que aplastaría el gráfico.</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------ mapa de palabras
    with t3:
        st.markdown("Cada punto es una palabra. Dos palabras quedan **cerca si aparecen en noticias parecidas**. "
                    "El color es su connotación.")
        a, b, cc, dd = st.columns(4)
        n_pal = a.slider("Palabras en el mapa", 100, 600, 250, step=50)
        metodo = b.radio("Proyección", ["PCA", "t-SNE"], horizontal=True,
                         help="PCA: proyección lineal que conserva la mayor varianza posible. t-SNE: proyección no lineal que "
                              "conserva los vecindarios; separa mejor los grupos, pero las distancias largas no se interpretan.")
        dims = 3 if cc.radio("Dimensiones", ["2D", "3D"], horizontal=True) == "3D" else 2
        foco = motor.limpiar(dd.text_input("Busca una palabra", "sera"))
        candidatas = con[con["total"] > 0].nlargest(n_pal, "total")
        if foco in d["indice"] and foco not in set(candidatas["palabra"]):
            candidatas = pd.concat([candidatas, con[con["palabra"] == foco]])
        coords, var = proyeccion_palabras(tuple(candidatas.index), dims, metodo)
        mapa = candidatas.assign(**{f"d{i + 1}": coords[:, i] for i in range(dims)})
        mapa["etiqueta"] = mapa["palabra"].map(bonita)
        mapa["tamaño"] = np.log1p(mapa["total"])
        vec = pd.DataFrame()
        if foco in d["indice"]:
            vec = motor.vecinas(d["vec_palabras"], d["vocab"], d["indice"][foco], 10)
        lim = float(np.quantile(mapa["z"].abs(), 0.95)) or 1
        comunes = dict(color="z", color_continuous_scale=ESCALA_CONNOTACION, range_color=(-lim, lim), size="tamaño",
                       hover_name="etiqueta", hover_data={"z": ":.2f", "total": True, "tamaño": False},
                       labels={"z": "connotación (z)", "total": "veces"}, size_max=18 if dims == 2 else 12)
        if dims == 2:
            fig = px.scatter(mapa, x="d1", y="d2", **comunes)
        else:
            fig = px.scatter_3d(mapa, x="d1", y="d2", z="d3", **comunes)
        resaltadas = mapa[mapa["palabra"].isin([foco] + list(vec.get("palabra", [])))]
        if dims == 2:
            fijas = mapa.nlargest(30, "total")
            fig.add_trace(go.Scatter(x=fijas["d1"], y=fijas["d2"], mode="text", text=fijas["etiqueta"], textfont=dict(size=10, color="#555"),
                                     hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=resaltadas["d1"], y=resaltadas["d2"], mode="markers+text", text=resaltadas["etiqueta"],
                                     textposition="top center", textfont=dict(size=13, color=TINTA),
                                     marker=dict(size=14, color="rgba(0,0,0,0)", line=dict(width=2, color=TINTA)),
                                     hoverinfo="skip", showlegend=False))
        else:
            fig.add_trace(go.Scatter3d(x=resaltadas["d1"], y=resaltadas["d2"], z=resaltadas["d3"], mode="markers+text",
                                       text=resaltadas["etiqueta"], textfont=dict(size=12, color=TINTA),
                                       marker=dict(size=6, color=TINTA, symbol="diamond"), hoverinfo="skip", showlegend=False))
        fig.update_layout(coloraxis_colorbar=dict(title="connotación", tickvals=[-lim, 0, lim], ticktext=["verdadera", "neutra", "falsa"]))
        fig.update_xaxes(showticklabels=False, title="")
        fig.update_yaxes(showticklabels=False, title="")
        if dims == 3:
            fig.update_scenes(xaxis=dict(showticklabels=False, title=""), yaxis=dict(showticklabels=False, title=""),
                              zaxis=dict(showticklabels=False, title=""))
        st.plotly_chart(estilo_figura(fig, 640), width="stretch")
        texto = "Cómo se construye: cada noticia se vuelve un vector TF-IDF; una descomposición en valores singulares (SVD) resume " \
                "las 13.951 palabras en 100 dimensiones (análisis semántico latente) y luego " + \
                ("PCA las lleva al plano." if metodo == "PCA" else "t-SNE las lleva al plano.")
        if var is not None:
            texto += f" Los ejes mostrados explican el {coma(var.sum() * 100)} % de la varianza de esas 100 dimensiones."
        if dims == 3:
            texto += " Arrastra para girar el mapa; rueda para acercar."
        st.markdown(f"<div class='nota'>{texto}</div>", unsafe_allow_html=True)
        if foco and foco not in d["indice"]:
            st.info(f"«{foco}» no está en el vocabulario (aparece en menos de 3 noticias o es una palabra vacía).")

    # ------------------------------------------------------------ explora una palabra
    with t4:
        palabra = motor.limpiar(st.text_input("Escribe una palabra", "aseguro",
                                              help="Sin tildes da igual: el texto se limpia igual que en el modelo."))
        if palabra not in d["indice"]:
            st.info(f"«{palabra}» no está en el vocabulario. Prueba con: será, podría, aseguró, gobierno, covid, pues.")
        else:
            fila = con[con["palabra"] == palabra].iloc[0]
            peso = modelo()["pesos_logistica"].get(palabra, np.nan)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Veces en verdaderas", f"{fila['en_verdaderas']:,}".replace(",", "."))
            m2.metric("Veces en falsas", f"{fila['en_falsas']:,}".replace(",", "."))
            m3.metric("Connotación (z)", f"{fila['z']:+.2f}".replace(".", ","),
                      help="Positivo: más propia de falsas. Más allá de ±1,96 es significativa al 5 %.")
            m4.metric("Peso en la regresión logística", "—" if np.isnan(peso) else f"{peso:+.2f}".replace(".", ","))
            lado = "falsas" if fila["z"] > 1.96 else "verdaderas" if fila["z"] < -1.96 else None
            st.markdown(f"<div class='nota'><b>{bonita(palabra)}</b> " + (f"es significativamente más propia de las noticias <b>{lado}</b>."
                        if lado else "no distingue entre verdaderas y falsas (|z| &lt; 1,96).") + "</div>", unsafe_allow_html=True)
            if palabra in ("ls", "cm", "cn", "dcuments"):
                st.warning("Curiosidad: esta «palabra» nace de noticias falsas que escriben «lоs» o «cоn» con una «о» del alfabeto "
                           "cirílico, idéntica a la vista. Al quitar lo que no es latino queda «ls». Puede ser un truco para esquivar "
                           "filtros automáticos, y el modelo lo aprendió como señal de falsedad.")
            izq, der = st.columns([1, 1])
            vec = motor.vecinas(d["vec_palabras"], d["vocab"], d["indice"][palabra], 12)
            vec = vec.merge(con[["palabra", "z"]], on="palabra", how="left")
            vec["etiqueta"] = vec["palabra"].map(bonita)
            fig = go.Figure(go.Bar(x=vec["similitud"], y=vec["etiqueta"], orientation="h",
                                   marker=dict(color=vec["z"], colorscale=ESCALA_CONNOTACION, cmin=-3, cmax=3),
                                   hovertemplate="%{y}: similitud %{x:.2f}<extra></extra>"))
            fig.update_layout(title=f"Palabras vecinas de «{bonita(palabra)}»", xaxis_title="similitud coseno en el espacio semántico",
                              yaxis=dict(autorange="reversed"))
            izq.plotly_chart(estilo_figura(fig, 470), width="stretch")
            with der:
                st.markdown(f"**«{bonita(palabra)}» en contexto**")
                for clase, color in [("falsa", FALSA), ("verdadera", VERDADERA)]:
                    filas = c[(c["clase"] == clase) & c["limpio"].str.contains(rf"\b{palabra}\b")]
                    st.markdown(f"<span style='color:{color};font-weight:700'>En noticias {clase}s</span> "
                                f"({len(filas)} noticias)", unsafe_allow_html=True)
                    for texto in filas["text"].head(3):
                        tokens = texto.replace("\n", " ").split(" ")
                        pos = next((i for i, t in enumerate(tokens) if palabra in motor.limpiar(t).split()), None)
                        if pos is None:
                            continue
                        trozo = [html.escape(t) for t in tokens[max(0, pos - 12): pos + 13]]
                        trozo[min(pos, 12)] = f"<mark>{trozo[min(pos, 12)]}</mark>"
                        st.markdown(f"<div class='nota' style='font-size:0.9rem'>… {' '.join(trozo)} …</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------ mapa de noticias
    with t5:
        st.markdown("Ahora cada punto es una **noticia**. Noticias con vocabulario parecido quedan cerca.")
        a, b, cc = st.columns([1.1, 1.3, 0.8])
        ejes = a.radio("Ejes", ["PCA", "dirigidos"], horizontal=True,
                       format_func={"PCA": "PCA (sin mirar la etiqueta)", "dirigidos": "Dirigidos por la regresión"}.get,
                       help="PCA escoge los ejes de mayor varianza sin saber cuáles noticias son falsas. «Dirigidos»: el eje 1 es "
                            "la dirección que mejor separa verdaderas de falsas; los otros son los componentes principales de lo que queda.")
        con_plano = b.toggle("Mostrar el plano de la regresión logística", value=False)
        dims = 3 if cc.radio("Dimensiones ", ["2D", "3D"], horizontal=True, index=1) == "3D" else 2
        color_por = "clase" if con_plano else st.radio("Color según", ["clase", "archivo", "tema"], horizontal=True)
        esp = espacio(ejes, dims)
        nombres = ["PC1", "PC2", "PC3"] if ejes == "PCA" else ["eje que separa", "PC1 del resto", "PC2 del resto"]
        nombres = nombres[:dims]
        mapa = sub.rename(columns={"particion": "archivo"}).copy()
        for i, nombre in enumerate(nombres):
            mapa[nombre] = esp["X"][sub.index, i]
        mapa["titular"] = mapa["titular"].str.replace("*NUMBER*", "#", regex=False)
        mapa["distancia al plano"] = esp["distancia"][sub.index]
        mapa["prob. falsa (plano)"] = esp["prob"][sub.index]
        mapa["clasificación"] = np.where(esp["pred"][sub.index] == mapa["falsa"].values, "bien", "mal")
        comunes = dict(color=color_por, hover_name="titular", opacity=0.75,
                       hover_data={"clase": True, "tema": True, "archivo": True, **{n: False for n in nombres}},
                       color_discrete_map=COLOR_CLASE if color_por == "clase" else None,
                       color_discrete_sequence=px.colors.qualitative.Safe, labels={n: n for n in nombres})
        if con_plano:
            comunes.update(symbol="clasificación", symbol_map={"bien": "circle", "mal": "x"},
                           category_orders={"clasificación": ["bien", "mal"]},
                           hover_data={**comunes["hover_data"], "clasificación": True, "distancia al plano": ":.3f",
                                       "prob. falsa (plano)": ":.0%"})
        if dims == 2:
            fig = px.scatter(mapa, x=nombres[0], y=nombres[1], **comunes)
        else:
            fig = px.scatter_3d(mapa, x=nombres[0], y=nombres[1], z=nombres[2], **comunes)
            fig.update_traces(marker=dict(size=3.5))
            if con_plano:
                fig.for_each_trace(lambda t: t.update(marker=dict(size=3.2, line=dict(width=0))) if "mal" in t.name else None)

        if con_plano:
            b0, bb = esp["b0"], esp["b"]
            rangos = [(mapa[n].min(), mapa[n].max()) for n in nombres]
            k = int(np.argmax(np.abs(bb)))                   # se despeja la coordenada con mayor coeficiente
            otros = [i for i in range(dims) if i != k]
            if dims == 3:
                g1, g2 = np.meshgrid(np.linspace(*rangos[otros[0]], 80), np.linspace(*rangos[otros[1]], 80))
                gk = -(b0 + bb[otros[0]] * g1 + bb[otros[1]] * g2) / bb[k]
                gk = np.where((gk >= rangos[k][0]) & (gk <= rangos[k][1]), gk, np.nan)
                malla = {otros[0]: g1, otros[1]: g2, k: gk}
                fig.add_trace(go.Surface(x=malla[0], y=malla[1], z=malla[2], opacity=0.22, showscale=False,
                                         colorscale=[[0, "#B8741A"], [1, "#B8741A"]], hoverinfo="skip", name="plano"))
            else:
                g = np.linspace(*rangos[otros[0]], 100)
                gk = -(b0 + bb[otros[0]] * g) / bb[k]
                ok = (gk >= rangos[k][0]) & (gk <= rangos[k][1])
                linea = {otros[0]: g[ok], k: gk[ok]}
                fig.add_trace(go.Scatter(x=linea[0], y=linea[1], mode="lines", line=dict(color=VERIFICAR, width=4),
                                         name="frontera", hoverinfo="skip"))
        st.plotly_chart(estilo_figura(fig, 660), width="stretch")

        if con_plano:
            todos = c.assign(pred=esp["pred"])
            aciertos = {p: (todos.loc[todos["particion"] == p, "pred"] == todos.loc[todos["particion"] == p, "falsa"]).mean() * 100
                        for p in ["entrenamiento", "desarrollo", "prueba"]}
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Acierto del plano · entrenamiento", f"{coma(aciertos['entrenamiento'])} %")
            m2.metric("· desarrollo", f"{coma(aciertos['desarrollo'])} %")
            m3.metric("· prueba", f"{coma(aciertos['prueba'])} %")
            m4.metric("Bosque aleatorio · desarrollo", f"{coma(modelo()['acierto']['desarrollo'])} %",
                      help="El modelo real usa las 10.535 palabras, no 3 coordenadas.")
            hist = px.histogram(mapa, x="distancia al plano", color="clase", color_discrete_map=COLOR_CLASE, barmode="overlay",
                                nbins=70, opacity=0.6, category_orders={"clase": ["verdadera", "falsa"]})
            hist.add_vline(x=0, line_color=TINTA, line_width=2)
            ymax = 1.0
            hist.add_annotation(x=0, y=ymax, yref="paper", xref="x", text="← lado «verdadera»   |   lado «falsa» →", showarrow=False,
                                yshift=12, font=dict(size=12, color=TINTA))
            hist.update_layout(title="¿Qué tan lejos del plano queda cada noticia?", yaxis_title="noticias",
                               xaxis_title="distancia con signo al plano")
            st.plotly_chart(estilo_figura(hist, 360), width="stretch")
            mal = (mapa["clasificación"] == "mal").mean() * 100
            st.markdown(
                "<div class='nota'><b>Cómo leerlo.</b> El plano naranja es la frontera de una regresión logística ajustada en este mismo "
                f"espacio de {dims} dimensiones, con el archivo de entrenamiento: b<sub>0</sub> + b·x = 0. De un lado el modelo dice "
                "«verdadera», del otro «falsa». Los <b>círculos</b> quedan del lado correcto; las <b>X</b> del lado equivocado "
                f"({coma(mal)} % de las noticias mostradas). La distancia al plano mide la seguridad: lejos = el modelo está seguro; "
                "cerca de 0 = duda. Una X lejos del plano es un error cometido con confianza.<br><br>"
                + ("Con ejes de PCA el plano separa poco: esos ejes se escogieron sin mirar la etiqueta y casi no traen información "
                   "sobre la clase. Cambia a <b>ejes dirigidos</b> y el plano se vuelve casi perpendicular al eje que separa."
                   if ejes == "PCA" else
                   "Con ejes dirigidos, el plano es casi perpendicular al «eje que separa», y en 3 dimensiones logra casi lo mismo que "
                   "con las 100 dimensiones. Aun así queda por debajo del bosque aleatorio, que usa las 10.535 palabras y no es lineal.")
                + "</div>", unsafe_allow_html=True)
        elif ejes == "PCA":
            st.markdown(f"<div class='nota'>PCA sobre el espacio semántico de 100 dimensiones: los {dims} componentes mostrados explican el "
                        f"{coma(esp['var'].sum() * 100)} % de la varianza. Colorea por <b>archivo</b> para ver el cambio de época: las noticias "
                        "de prueba (2020-2021, con covid) se cargan hacia una región propia; con solo 3 coordenadas se distingue el "
                        "archivo de prueba en el 88 % de los casos. Colorea por <b>clase</b> para ver que verdaderas y falsas "
                        "se superponen. Activa el plano para ver cómo las separaría una regresión logística.</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='nota'>El «eje que separa» es la dirección del espacio semántico que mejor distingue verdaderas de "
                        "falsas (los coeficientes de una regresión logística). Los otros ejes resumen lo que queda. Colorea por clase: "
                        "ahora sí se ven dos nubes, corridas a lado y lado del eje.</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------ estilo
    with t6:
        st.markdown("Rasgos que no dependen del tema, solo de **cómo** está escrita la noticia.")
        a, b = st.columns([1, 1])
        rasgo = a.selectbox("Rasgo", list(motor.ESTILO), format_func=motor.ESTILO.get)
        por_archivo = b.checkbox("Separar por archivo")
        datos = sub.rename(columns={"particion": "archivo"})
        fig = px.box(datos, x="archivo" if por_archivo else "clase", y=rasgo, color="clase", color_discrete_map=COLOR_CLASE,
                     points="outliers", log_y=(rasgo == "caracteres"), labels={rasgo: motor.ESTILO[rasgo]},
                     category_orders={"clase": ["verdadera", "falsa"]})
        st.plotly_chart(estilo_figura(fig, 470), width="stretch")
        medianas = sub.groupby("clase")[list(motor.ESTILO)].median().rename(columns=motor.ESTILO).T.round(2)
        st.dataframe(medianas[["verdadera", "falsa"]], width="stretch")
        st.markdown("<div class='nota'>Las verdaderas son más largas y citan más cifras (el doble en promedio). Las falsas usan "
                    "cinco veces más signos de exclamación en promedio; la mediana es 0 en ambas porque la mayoría no usa ninguno. En el cuaderno, un modelo con solo estos seis rasgos, sin leer ninguna palabra, acierta el 68 %.</div>",
                    unsafe_allow_html=True)

# ================================================================== FASE 2
elif fase.startswith("2"):
    st.title("¿Esta noticia es falsa?")
    m = modelo()
    a, b, cc = st.columns(3)
    a.metric("Modelo", "Bosque aleatorio", help="500 árboles de decisión sobre la matriz TF-IDF, igual que en el cuaderno.")
    b.metric("Acierto en desarrollo", f"{m['acierto']['desarrollo']:.1f} %".replace(".", ","))
    cc.metric("Acierto en prueba (otra época)", f"{m['acierto']['prueba']:.1f} %".replace(".", ","))

    modo = st.radio("¿Qué quieres clasificar?", ["Una URL", "Un texto pegado", "Un ejemplo del archivo de prueba"], horizontal=True)
    texto, del_corpus, realidad = None, False, None
    if modo == "Una URL":
        url = st.text_input("Dirección de la noticia", placeholder="https://…")
        if st.button("Leer y clasificar", type="primary") and url:
            try:
                titulo, cuerpo = leer_url(url.strip())
                st.session_state["leido"] = (titulo, cuerpo)
            except Exception as error:
                st.session_state.pop("leido", None)
                st.error(f"No pude leer esa página ({type(error).__name__}). Algunos sitios bloquean la lectura automática: "
                         "copia el texto de la noticia y usa «Un texto pegado».")
        if "leido" in st.session_state:
            titulo, cuerpo = st.session_state["leido"]
            if len(cuerpo) < 200:
                st.warning("La página casi no tiene texto de noticia. Prueba pegando el texto.")
            else:
                texto = cuerpo if cuerpo.startswith(titulo[:40]) else f"{titulo}\n{cuerpo}"
                with st.expander(f"Texto extraído: {titulo or 'sin título'} ({len(texto):,} caracteres)".replace(",", ".")):
                    st.write(texto[:4000] + ("…" if len(texto) > 4000 else ""))
    elif modo == "Un texto pegado":
        pegado = st.text_area("Pega el titular y el cuerpo de la noticia", height=200)
        if pegado.strip():
            texto = pegado
    else:
        prueba = c[c["particion"] == "prueba"]
        otra = st.button("Otra noticia al azar", type="primary")
        if otra or "ejemplo" not in st.session_state:
            st.session_state["ejemplo"] = int(np.random.default_rng().choice(prueba.index))
        fila = c.loc[st.session_state["ejemplo"]]
        texto, del_corpus, realidad = fila["text"], True, fila["clase"]
        st.caption(f"Tema: {fila['tema']}. En el corpus, los números vienen reemplazados por *NUMBER*.")

    if texto:
        r = clasificar(texto, del_corpus)
        p = r["p"]
        accion = r["accion"]
        st.markdown("---")
        izq, der = st.columns([1, 1.2])
        with izq:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number=dict(suffix=" %", font=dict(size=46)),
                title=dict(text="Probabilidad de que sea falsa"),
                gauge=dict(axis=dict(range=[0, 100], tickvals=[0, 40, 57.5, 100], ticktext=["0", "40", "57,5", "100"]),
                           bar=dict(color=TINTA, thickness=0.25),
                           steps=[dict(range=[0, 40], color="#CFE3EA"), dict(range=[40, 57.5], color="#F6E2BF"),
                                  dict(range=[57.5, 100], color="#F3C6CD")])))
            fig = estilo_figura(fig, 300)
            fig.update_layout(margin=dict(l=40, r=40, t=60, b=10))
            st.plotly_chart(fig, width="stretch")
        with der:
            color = COLOR_ACCION[accion]
            st.markdown(f"<div style='margin:30px 0 14px 0'><span class='sello' style='color:{color};border-color:{color}'>"
                        f"{accion.upper()}</span></div>", unsafe_allow_html=True)
            frases = {"etiquetar": "Poco riesgo: puede circular con la etiqueta «no verificada».",
                      "verificar": "El modelo duda: esta noticia debe revisarla una persona.",
                      "bloquear": "Alto riesgo: el modelo la considera muy probablemente falsa."}
            st.markdown(f"**{frases[accion]}**  \nRegla del cuaderno: etiquetar si p < 0,40 · verificar entre 0,40 y 0,575 · "
                        "bloquear si p ≥ 0,575.")
            if realidad:
                acierto = (p >= 0.5) == (realidad == "falsa")
                st.markdown(f"En el corpus esta noticia es **{realidad}**: el modelo "
                            + ("**acertó** ✔" if acierto else "**se equivocó** ✘") + " (con corte en 0,5).")
        if len(r["limpio"].split()) < 80:
            st.warning("El texto es corto: con pocas palabras la predicción es poco confiable.")

        aportes = r["aportes"].copy()
        st.subheader("La lectura, palabra por palabra")
        st.caption("Pulsa ▶ para ver cómo cambia la probabilidad a medida que el modelo «lee» la noticia. "
                   "También puedes arrastrar el control de abajo.")
        st.plotly_chart(lectura_animada(texto, del_corpus, r), width="stretch")
        st.markdown(
            "<div class='nota'><b>Cómo leerla.</b> Antes de leer, la probabilidad es el <b>punto de partida</b>: la proporción de "
            f"falsas en los datos con que se entrenaron los árboles ({coma(r['inicio'] * 100)} %, porque el corpus está equilibrado). "
            "Cada palabra con peso la sube (hacia falsa) o la baja (hacia verdadera). Al final se suma <b>lo que la noticia no dice</b>: "
            "palabras ausentes que también pesan, como no citar cifras. El último punto es la <b>probabilidad final</b>. Las franjas son la "
            "regla del cuaderno: azul = etiquetar, naranja = verificar, roja = bloquear.<br><br>"
            "<b>Ojo:</b> el modelo no lee en orden; ve la noticia como una bolsa de palabras. Para contarlo como una lectura, cada palabra "
            "suma su aporte total en el lugar donde aparece por primera vez. El camino depende de ese orden, pero el punto final no: "
            "los aportes suman exactamente la probabilidad del bosque (descomposición de Saabas sobre los 500 árboles).</div>",
            unsafe_allow_html=True)

        with st.expander("Ver los aportes ordenados de mayor a menor (cascada)"):
            k = st.slider("Palabras en la cascada", 6, 25, 12)
            top = aportes.head(k).iloc[::-1]
            resto = aportes["aporte"].sum() - top["aporte"].sum()
            nombres = ["punto de partida"] + [bonita(w) if e else f"sin «{bonita(w)}»" for w, e in zip(top["palabra"], top["en_el_texto"])] \
                      + ["el resto de palabras", "probabilidad final"]
            valores = [r["inicio"]] + list(top["aporte"]) + [resto, p]
            fig = go.Figure(go.Waterfall(orientation="h", y=nombres, x=[v * 100 for v in valores],
                                         measure=["absolute"] + ["relative"] * (len(top) + 1) + ["total"],
                                         increasing=dict(marker=dict(color=FALSA)), decreasing=dict(marker=dict(color=VERDADERA)),
                                         totals=dict(marker=dict(color=TINTA)), connector=dict(line=dict(color="#C9CED6")),
                                         text=[f"{v * 100:+.1f}".replace(".", ",") if 0 < i < len(valores) - 1 else f"{coma(v * 100)} %"
                                               for i, v in enumerate(valores)], textposition="outside",
                                         hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
            acumulado = np.cumsum([r["inicio"]] + list(top["aporte"]) + [resto]) * 100
            bajo_x, alto_x = max(0, min(acumulado.min(), p * 100) - 8), min(100, max(acumulado.max(), p * 100) + 8)
            fig.update_layout(xaxis_title="probabilidad de ser falsa (%)", yaxis=dict(autorange="reversed"), showlegend=False,
                              xaxis_range=[bajo_x, alto_x])
            st.plotly_chart(estilo_figura(fig, 34 * (k + 3) + 120), width="stretch")
            st.caption("Aquí las palabras van ordenadas por el tamaño de su aporte, no por su lugar en el texto. «sin …» = palabra "
                       "ausente que también pesa. Las barras del inicio y del final empiezan en 0; el eje está recortado.")

        st.subheader("La noticia, coloreada por el modelo")
        presentes = aportes[aportes["en_el_texto"]].set_index("palabra")["aporte"]
        maximo = float(presentes.abs().max()) if len(presentes) else 1.0
        partes = []
        for trozo in re.split(r"(\s+)", texto[:6000]):
            if not trozo or trozo.isspace():
                partes.append("<br>" if "\n" in (trozo or "") else " ")
                continue
            claves = motor.limpiar(trozo if del_corpus else motor.como_el_corpus(trozo)).split()
            valor = sum(presentes.get(w, 0.0) for w in claves)
            if valor == 0:
                partes.append(html.escape(trozo))
                continue
            intensidad = min(1.0, abs(valor) / maximo)
            rgb = "200,16,46" if valor > 0 else "31,111,139"
            letra = "#fff" if intensidad > 0.55 else TINTA
            partes.append(f"<span title='{html.escape(' '.join(claves))}: {valor * 100:+.2f} puntos' "
                          f"style='background:rgba({rgb},{0.12 + 0.78 * intensidad:.2f});color:{letra};border-radius:4px;"
                          f"padding:1px 3px'>{html.escape(trozo)}</span>")
        st.markdown(f"<div class='texto-resaltado'>{''.join(partes)}{'…' if len(texto) > 6000 else ''}</div>", unsafe_allow_html=True)
        st.caption("Pasa el cursor sobre una palabra coloreada para ver cuántos puntos aportó. Más intenso = más peso.")

        st.subheader("Su estilo, comparado con el corpus")
        medianas = c.groupby("clase")[list(motor.ESTILO)].median()
        filas = []
        for rasgo, nombre in motor.ESTILO.items():
            v, mv, mf = r["estilo"][rasgo], medianas.loc["verdadera", rasgo], medianas.loc["falsa", rasgo]
            filas.append({"rasgo": nombre, "esta noticia": round(v, 2), "mediana verdaderas": round(mv, 2),
                          "mediana falsas": round(mf, 2),
                          "se parece más a": "—" if mv == mf else ("verdaderas" if abs(v - mv) < abs(v - mf) else "falsas")})
        st.dataframe(pd.DataFrame(filas), width="stretch", hide_index=True)

        with st.expander("¿Por qué este tablero usa el bosque aleatorio y no BETO?"):
            st.markdown(POR_QUE_NO_BETO)

        with st.expander("Antes de creerle al modelo"):
            st.markdown("- Aprendió de noticias de México y España de 2017 a 2021; con medios, países o temas distintos se equivoca más.\n"
                        "- Detecta **estilo**, no verifica hechos: una falsa bien redactada, con cifras y citas, puede pasar como verdadera.\n"
                        "- Por eso la regla manda los casos dudosos a una persona. El modelo ordena por riesgo; no reemplaza al verificador.")

# ================================================================== SOBRE EL PROYECTO
else:
    st.title("Sobre el proyecto")
    st.markdown(f"""
**Pregunta.** Un medio regional recibe decenas de noticias al día y tiene dos verificadores. ¿Qué noticias se bloquean,
cuáles se etiquetan y cuáles se mandan a una persona?

**Datos.** *Spanish Fake News Corpus* (Posadas-Durán, Gómez-Adorno, Sidorov y Moreno, 2019; licencia CC BY 4.0):
noticias en español etiquetadas a mano, en tres archivos (entrenamiento, desarrollo y prueba, este último de 2020-2021).
El medio y el enlace no entran al modelo, porque delatan la respuesta.

**Método.** Limpieza del texto → TF-IDF → bosque aleatorio de 500 árboles, escogido entre tres modelos con el archivo
de desarrollo y medido una sola vez en prueba.

**La decisión en tres frases**
1. **Qué recomiendo:** aplicar el bosque aleatorio con tres salidas: etiquetar si p < 0,40, mandar al verificador si 0,40 ≤ p < 0,575 y bloquear si p ≥ 0,575.
2. **Por qué:** le gana a la regla del largo (71,9 % contra 63,8 % de exactitud en prueba) y baja el costo de 500 a 128 por cada 100 noticias.
3. **Qué tan seguro estoy y qué lo cambiaría:** moderadamente: en prueba el acierto cae de 80,4 % a 71,9 % y el 39,7 % iría al verificador; reentrenar con noticias recientes verificadas lo cambiaría.

**¿Por qué no BETO?**
{POR_QUE_NO_BETO}

Cuaderno, código y presentación: [{REPO.split('/', 3)[3]}]({REPO})

*Taller en Ciencia de Datos y Aprendizaje Automático · Especialización en Estadística · UNAL Manizales · 2026-II*
""")
