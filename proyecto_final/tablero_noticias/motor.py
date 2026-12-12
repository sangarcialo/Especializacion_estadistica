"""Motor del tablero: el mismo preprocesamiento y el mismo modelo del cuaderno p06_noticias_falsas.ipynb.

Aquí no hay nada de Streamlit. El tablero (tablero.py) llama estas funciones y guarda en caché
lo que devuelven, para no recalcular en cada clic.
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# La regla de decisión escogida en el cuaderno (sección 4.1), con los costos 10, 5 y 1.
UMBRAL_BAJO, UMBRAL_ALTO = 0.40, 0.575

PALABRAS_VACIAS = """de la que el en y a los del se las por un para con no una su al lo como mas pero sus le ya o
este si porque esta entre cuando muy sin sobre tambien me hasta hay donde quien desde todo nos durante
todos uno les ni contra otros ese eso ante ellos e esto mi antes algunos unos yo otro otras otra tanto esa
estos mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros es son fue ha han era ser sido""".split()

ESTILO = {"caracteres": "Largo del texto (caracteres)",
          "pct_mayusculas": "% de letras en mayúscula",
          "exclamaciones": "Signos de exclamación por cada 100 palabras",
          "comillas": "Comillas por cada 100 palabras",
          "cifras": "Cifras por cada 100 palabras",
          "largo_palabra": "Letras promedio por palabra"}


# ------------------------------------------------------------------ preprocesamiento
def limpiar(texto):
    """Igual que en el cuaderno: minúsculas, sin tildes, sin puntuación y con las marcas del corpus como palabras."""
    texto = texto.replace("*NUMBER*", " numtoken ").replace("*URL*", " urltoken ").lower()
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    texto = re.sub(r"[^a-z\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def como_el_corpus(texto):
    """Una noticia nueva trae cifras y direcciones; el corpus las trae reemplazadas por *NUMBER* y *URL*.
    Sin este paso el modelo nunca vería 'numtoken', que es su señal más fuerte."""
    texto = re.sub(r"(https?://\S+|www\.\S+)", "*URL*", texto)
    return re.sub(r"\d+(?:[.,]\d+)*", "*NUMBER*", texto)


def rasgos_estilo(textos):
    """Los seis rasgos de estilo del cuaderno, para una serie de textos ya en formato del corpus."""
    textos = pd.Series(textos)
    palabras = textos.map(limpiar).str.split().str.len().clip(lower=1)
    letras = textos.str.count(r"[A-Za-zÁÉÍÓÚÑáéíóúñ]").clip(lower=1)
    return pd.DataFrame({
        "caracteres": textos.str.len(),
        "pct_mayusculas": textos.str.count(r"[A-ZÁÉÍÓÚÑ]") / letras * 100,
        "exclamaciones": textos.str.count(r"[!¡]") / palabras * 100,
        "comillas": textos.str.count(r"[\"“”«»]") / palabras * 100,
        "cifras": textos.str.count(r"\*NUMBER\*") / palabras * 100,
        "largo_palabra": textos.map(limpiar).str.replace(" ", "").str.len() / palabras,
    })


def cargar_corpus(ruta):
    corpus = pd.read_csv(ruta)
    corpus["limpio"] = corpus["text"].map(limpiar)
    corpus["clase"] = corpus["falsa"].map({0: "verdadera", 1: "falsa"})
    corpus["titular"] = corpus["text"].str.split("\n").str[0].str.slice(0, 110)
    return pd.concat([corpus, rasgos_estilo(corpus["text"])], axis=1)


# ------------------------------------------------------------------ fase 1: descripción
def describir(corpus):
    """Conteos de palabras y espacio semántico (LSA) sobre todo el corpus."""
    conteo = CountVectorizer(stop_words=PALABRAS_VACIAS, min_df=3)
    C = conteo.fit_transform(corpus["limpio"]).tocsr()
    vocab = conteo.get_feature_names_out()

    # Espacio semántico: TF-IDF -> SVD truncada a 100 dimensiones (análisis semántico latente).
    tfidf = TfidfVectorizer(vocabulary=conteo.vocabulary_)
    T = tfidf.fit_transform(corpus["limpio"])
    svd = TruncatedSVD(n_components=100, random_state=42).fit(T)
    vec_palabras = svd.components_.T * svd.singular_values_           # una fila por palabra
    vec_palabras = vec_palabras / np.linalg.norm(vec_palabras, axis=1, keepdims=True).clip(1e-9)
    vec_noticias = svd.transform(T)                                      # una fila por noticia
    vec_noticias = vec_noticias / np.linalg.norm(vec_noticias, axis=1, keepdims=True).clip(1e-9)
    return {"C": C, "vocab": vocab, "indice": {p: i for i, p in enumerate(vocab)},
            "vec_palabras": vec_palabras, "vec_noticias": vec_noticias}


def connotacion(C, filas_mask, falsa):
    """Log-odds con prior de Dirichlet informativo (Monroe, Colaresi y Quinn, 2008).

    Para cada palabra compara su frecuencia relativa en falsas y en verdaderas, con un suavizado que
    toma como prior la frecuencia en todo el subconjunto. Devuelve un puntaje z: positivo = connotación
    de falsa, negativo = de verdadera; |z| > 1,96 es una diferencia significativa al 5 %.
    """
    falsa = np.asarray(falsa)
    mask = np.asarray(filas_mask)
    yf = np.asarray(C[mask & (falsa == 1)].sum(axis=0)).ravel().astype(float)
    yv = np.asarray(C[mask & (falsa == 0)].sum(axis=0)).ravel().astype(float)
    prior = yf + yv                       # prior: frecuencias del subconjunto completo
    a0 = prior.sum()
    nf, nv = yf.sum(), yv.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.log((yf + prior) / (nf + a0 - yf - prior)) - np.log((yv + prior) / (nv + a0 - yv - prior))
        var = 1 / (yf + prior) + 1 / (yv + prior)
        z = np.where(prior > 0, delta / np.sqrt(var), 0.0)
    return pd.DataFrame({"z": z, "en_falsas": yf.astype(int), "en_verdaderas": yv.astype(int), "total": (yf + yv).astype(int)})


def proyectar_palabras(vec_palabras, indices, dims, metodo):
    """Lleva los vectores de las palabras escogidas a 2 o 3 dimensiones."""
    X = vec_palabras[indices]
    if metodo == "PCA":
        pca = PCA(n_components=dims, random_state=42).fit(X)
        return pca.transform(X), pca.explained_variance_ratio_
    from sklearn.manifold import TSNE
    return TSNE(n_components=dims, perplexity=min(30, len(indices) - 1), random_state=42, init="pca").fit_transform(X), None


def espacio_noticias(vec_noticias, falsa, entrena, ejes, dims):
    """Coordenadas de cada noticia en 2 o 3 dimensiones y el hiperplano de una regresión logística en ese mismo espacio.

    ejes = "PCA": los ejes de mayor varianza, escogidos sin mirar la etiqueta.
    ejes = "dirigidos": el eje 1 es la dirección que mejor separa las clases (los coeficientes de una regresión
    logística sobre las 100 dimensiones); los demás son los componentes principales de lo que queda.
    El hiperplano se ajusta en el espacio que se dibuja, con el archivo de entrenamiento, para poder verlo:
    b0 + b·x = 0. La distancia con signo de cada noticia al plano es (b0 + b·x) / ||b||.
    """
    falsa = np.asarray(falsa)
    entrena = np.asarray(entrena)
    if ejes == "PCA":
        pca = PCA(n_components=dims, random_state=42).fit(vec_noticias)
        X, var = pca.transform(vec_noticias), pca.explained_variance_ratio_
    else:
        guia = LogisticRegression(max_iter=3000).fit(vec_noticias[entrena], falsa[entrena])
        w = guia.coef_[0] / np.linalg.norm(guia.coef_[0])
        eje1 = vec_noticias @ w
        resto = vec_noticias - np.outer(eje1, w)
        pca = PCA(n_components=dims - 1, random_state=42).fit(resto[entrena])
        X, var = np.column_stack([eje1, pca.transform(resto)]), None
    plano = LogisticRegression(max_iter=3000).fit(X[entrena], falsa[entrena])
    b0, b = float(plano.intercept_[0]), plano.coef_[0]
    return {"X": X, "var": var, "b0": b0, "b": b,
            "distancia": (X @ b + b0) / np.linalg.norm(b),
            "prob": plano.predict_proba(X)[:, 1], "pred": plano.predict(X)}


def vecinas(vec_palabras, vocab, palabra_idx, k=12):
    sim = vec_palabras @ vec_palabras[palabra_idx]
    orden = np.argsort(-sim)
    orden = [i for i in orden if i != palabra_idx][:k]
    return pd.DataFrame({"palabra": vocab[orden], "similitud": sim[orden]})


# ------------------------------------------------------------------ fase 2: modelo
def entrenar(corpus):
    """El bosque aleatorio del cuaderno, entrenado solo con el archivo de entrenamiento."""
    entrena = corpus[corpus["particion"] == "entrenamiento"]
    vectorizador = TfidfVectorizer(stop_words=PALABRAS_VACIAS, min_df=2)
    X = vectorizador.fit_transform(entrena["limpio"])
    bosque = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1).fit(X, entrena["falsa"])
    logistica = LogisticRegression(max_iter=2000).fit(X, entrena["falsa"])
    acierto = {}
    for nombre in ["desarrollo", "prueba"]:
        parte = corpus[corpus["particion"] == nombre]
        acierto[nombre] = float((bosque.predict(vectorizador.transform(parte["limpio"])) == parte["falsa"]).mean() * 100)
    pesos = pd.Series(logistica.coef_[0], index=vectorizador.get_feature_names_out())
    return {"vectorizador": vectorizador, "bosque": bosque, "pesos_logistica": pesos, "acierto": acierto}


def accion(p):
    if p >= UMBRAL_ALTO:
        return "bloquear"
    return "etiquetar" if p < UMBRAL_BAJO else "verificar"


def contribuciones(bosque, x):
    """Descompone la probabilidad del bosque en aportes por palabra (método de Saabas).

    En cada árbol, la noticia baja de la raíz a una hoja; cada vez que una pregunta sobre una palabra
    cambia la proporción de falsas del nodo, ese cambio se le abona a la palabra. Promediando los 500
    árboles: probabilidad = punto de partida + suma de aportes, exactamente.
    """
    camino, punteros = bosque.decision_path(x)
    camino = camino.indices
    aportes = np.zeros(x.shape[1])
    inicio = 0.0
    for t, arbol in enumerate(bosque.estimators_):
        nodos = camino[(camino >= punteros[t]) & (camino < punteros[t + 1])] - punteros[t]
        valores = arbol.tree_.value[:, 0, :]
        prop = valores[:, 1] / valores.sum(axis=1)
        inicio += prop[nodos[0]]
        variables = arbol.tree_.feature
        for a, b in zip(nodos[:-1], nodos[1:]):
            aportes[variables[a]] += prop[b] - prop[a]
    n = len(bosque.estimators_)
    return inicio / n, aportes / n


def clasificar(modelo, texto, del_corpus=False):
    """Probabilidad, acción y aportes de cada palabra. Un texto del corpus ya viene con sus marcas."""
    texto_corpus = texto if del_corpus else como_el_corpus(texto)
    limpio = limpiar(texto_corpus)
    x = modelo["vectorizador"].transform([limpio])
    p = float(modelo["bosque"].predict_proba(x)[0, 1])
    inicio, aportes = contribuciones(modelo["bosque"], x)
    vocab = modelo["vectorizador"].get_feature_names_out()
    presentes = set(x.indices)
    tabla = pd.DataFrame({"palabra": vocab, "aporte": aportes})
    tabla["en_el_texto"] = [i in presentes for i in range(len(vocab))]
    tabla = tabla[tabla["aporte"] != 0].sort_values("aporte", key=np.abs, ascending=False)
    return {"p": p, "accion": accion(p), "inicio": inicio, "aportes": tabla, "limpio": limpio,
            "texto_corpus": texto_corpus, "palabras_conocidas": len(presentes),
            "estilo": rasgos_estilo([texto_corpus]).iloc[0]}


# ------------------------------------------------------------------ leer una URL
def leer_url(url):
    """Baja la página y extrae el titular y el cuerpo de la noticia (sin menús ni publicidad)."""
    import requests
    import trafilatura
    respuesta = requests.get(url, timeout=20, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"})
    respuesta.raise_for_status()
    html = respuesta.text
    cuerpo = trafilatura.extract(html, include_comments=False, include_tables=False) or ""
    meta = trafilatura.extract_metadata(html)
    titulo = (meta.title if meta and meta.title else "").strip()
    return titulo, cuerpo.strip()
