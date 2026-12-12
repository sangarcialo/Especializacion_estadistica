# Proyecto final · Noticias falsas

Taller en Ciencia de Datos y Aprendizaje Automático · Especialización en Estadística · UNAL Manizales · 2026-II

Clasificar noticias en español como verdaderas o falsas y convertir la probabilidad del modelo en una regla de tres salidas: **bloquear**, **mandar a un verificador** o **etiquetar**.

## Qué hay en esta carpeta

| Archivo | Qué es |
|---|---|
| [p06_noticias_falsas.ipynb](p06_noticias_falsas.ipynb) | El cuaderno completo: datos, limpieza, preprocesamiento del texto, TF-IDF, tres modelos contra una línea base, explicación y regla de decisión. |
| [tablero_noticias/](tablero_noticias/) | El tablero en Streamlit, en dos fases: **explorar** las palabras (nubes, connotación, mapas en 2D y 3D con PCA, palabras vecinas, estilo) y **clasificar** una noticia nueva por URL o texto, con las palabras que más pesaron en la decisión. |
| [presentacion_noticias_falsas.pptx](presentacion_noticias_falsas.pptx) | Las 10 diapositivas de la sustentación. |

**Tablero desplegado:** _(pegar aquí el enlace de share.streamlit.io)_

## La decisión en tres frases

1. **Qué recomiendo:** aplicar el bosque aleatorio con tres salidas: etiquetar si p < 0,40, mandar al verificador si 0,40 ≤ p < 0,575 y bloquear si p ≥ 0,575.
2. **Por qué:** le gana a la regla del largo (71,9 % contra 63,8 % de exactitud en prueba) y baja el costo de 500 a 128 por cada 100 noticias.
3. **Qué tan seguro estoy y qué lo cambiaría:** moderadamente: en prueba el acierto cae de 80,4 % a 71,9 % y el 39,7 % iría al verificador; reentrenar con noticias recientes verificadas lo cambiaría.

## Cómo correrlo desde un clon limpio

El cuaderno descarga solo el corpus con las herramientas del curso (clona [taller-cd-ml-2026-2](https://github.com/cmorregof/taller-cd-ml-2026-2) si no lo encuentra). Funciona en Colab sin instalar nada; en un computador propio hace falta además `openpyxl` para leer los Excel del corpus.

```bash
pip install pandas numpy matplotlib scikit-learn scipy openpyxl
jupyter nbconvert --to notebook --execute p06_noticias_falsas.ipynb
```

La última celda guarda `tablero_noticias/datos/corpus.csv.gz`, el corpus limpio. El tablero vuelve a entrenar con él el mismo modelo del cuaderno (código en `tablero_noticias/motor.py`). Para verlo:

```bash
cd tablero_noticias
pip install -r requirements.txt
streamlit run tablero.py
```

Para desplegarlo: en [share.streamlit.io](https://share.streamlit.io), crear una aplicación con este repositorio, la rama `main` y el archivo `proyecto_final/tablero_noticias/tablero.py`.

## Fuente

Posadas-Durán, J. P., Gómez-Adorno, H., Sidorov, G. y Moreno, J. J. (2019). *Detection of fake news in a new corpus for the Spanish language*. Journal of Intelligent & Fuzzy Systems, 36(5), 4869-4876. Corpus: [jpposadas/FakeNewsCorpusSpanish](https://github.com/jpposadas/FakeNewsCorpusSpanish), licencia CC BY 4.0.
