# Memo · ¿Bloquear, etiquetar o verificar? Una regla para las noticias que llegan al medio

**Para:** jefa de verificación del medio · **De:** Santiago García · **Fecha:** 15 de diciembre de 2026
**Proyecto final** · Taller en Ciencia de Datos y Aprendizaje Automático · Especialización en Estadística · UNAL Manizales

**Tablero en vivo:** _(pegar aquí el enlace de share.streamlit.io)_

## La decisión en tres frases

1. **Qué recomiendo:** pasar cada noticia por el bosque aleatorio y actuar según la probabilidad de que sea falsa: etiquetar si es menor que 0,40, mandar a un verificador entre 0,40 y 0,575, y bloquear desde 0,575.
2. **Por qué:** en noticias que el modelo nunca vio acierta 71,9 %, contra 63,8 % de la regla del largo del texto. Con las tres salidas, el costo de equivocarse baja de 500 a 128 por cada 100 noticias.
3. **Qué tan seguro estoy y qué lo cambiaría:** moderadamente. Con noticias de otra época el acierto cae de 80,4 % a 71,9 % y el 39,7 % de las noticias iría a un verificador. Reentrenarlo con noticias recientes ya verificadas lo cambiaría.

## Lo que hay detrás

- **Datos:** 1.543 noticias en español del Spanish Fake News Corpus, etiquetadas a mano: 676 para entrenar, 291 para escoger el modelo y 572 para la prueba final. La prueba es de 2020-2021, con covid. El medio y el enlace quedan fuera, porque delatan la respuesta sin leer el texto.
- **Método:** con TF-IDF, cada noticia se vuelve una fila de 10.535 números, uno por palabra del vocabulario. Se compararon una línea base (el largo del texto), Naive Bayes, regresión logística, un bosque aleatorio de 500 árboles y, como experimento, BETO, un BERT en español.
- **Resultado:** el bosque es el mejor en prueba. BETO saca 86,3 % en desarrollo, pero cae a 64,0 % en prueba (McNemar p = 0,003 a favor del bosque). Por eso el tablero usa el bosque.
- **Riesgos:** una falsa bien redactada puede pasar, porque el modelo aprendió sobre todo estilo: cifras y verbos de atribución en las verdaderas, futuro y tono coloquial en las falsas. Además, un error puede bloquear a un medio legítimo. Por eso lo dudoso lo decide una persona.

---

## Anexo técnico

| Archivo | Qué es |
|---|---|
| [congelar_datos.py](congelar_datos.py) | Congela los datos: baja los tres archivos originales del corpus en un commit fijo, verifica su huella SHA-256 y los guarda en [datos/](datos/), con su procedencia. |
| [p06_noticias_falsas.ipynb](p06_noticias_falsas.ipynb) | El cuaderno, con salidas guardadas. Tiene las cuatro secciones: formulación (con la formulación matemática), datos, modelado (línea base, tres modelos y BETO, con una partición sin fuga) y comunicación. |
| [tablero_noticias/](tablero_noticias/) | El tablero en Streamlit. La fase 1 explora las palabras; la fase 2 clasifica una noticia por URL o por texto y muestra, palabra por palabra, cómo se mueve la probabilidad. |
| [presentacion_noticias_falsas.pptx](presentacion_noticias_falsas.pptx) · [.pdf](presentacion_noticias_falsas.pdf) | Las 10 diapositivas de la sustentación, en PowerPoint (con las notas del orador) y en PDF. |
| [linkedin/](linkedin/) | El borrador del post de LinkedIn y su gráfica propia, con el script que la hace. |
| [experimentos/](experimentos/) · [beto/](beto/) | Los experimentos para mejorar las métricas: reducción de dimensión, agrupamiento y transfer learning con BETO. Incluyen las probabilidades guardadas que lee el cuaderno. |

### Cómo correrlo desde un clon limpio

```bash
git clone https://github.com/sangarcialo/Especializacion_estadistica.git
cd Especializacion_estadistica/proyecto_final
pip install pandas numpy matplotlib scipy scikit-learn openpyxl requests nbconvert ipykernel
python congelar_datos.py          # opcional: la copia congelada ya viene en datos/
python -m nbconvert --to notebook --execute p06_noticias_falsas.ipynb --output p06_ejecutado.ipynb
```

La primera celda del cuaderno trae las herramientas del curso: si no las encuentra, clona [taller-cd-ml-2026-2](https://github.com/cmorregof/taller-cd-ml-2026-2). La última celda guarda `tablero_noticias/datos/corpus.csv.gz`. Con ese archivo, el tablero vuelve a entrenar el mismo modelo del cuaderno; el código está en `tablero_noticias/motor.py`.

```bash
cd tablero_noticias
pip install -r requirements.txt
streamlit run tablero.py
```

Para desplegarlo: en [share.streamlit.io](https://share.streamlit.io), crear una aplicación con este repositorio, la rama `main` y el archivo `proyecto_final/tablero_noticias/tablero.py`.

### Fuente

Posadas-Durán, J. P., Gómez-Adorno, H., Sidorov, G. y Moreno, J. J. (2019). *Detection of fake news in a new corpus for the Spanish language*. Journal of Intelligent & Fuzzy Systems, 36(5), 4869-4876. Corpus: [jpposadas/FakeNewsCorpusSpanish](https://github.com/jpposadas/FakeNewsCorpusSpanish), commit `732f487`, licencia CC BY 4.0.
