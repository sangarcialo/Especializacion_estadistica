# Borrador del post de LinkedIn

Imagen: `grafica_post.png` (gráfica propia, hecha con `grafica_post.py` a partir de las cifras del cuaderno).

---

**¿Puede un computador distinguir una noticia falsa de una verdadera? Más o menos, y la parte interesante es el "menos".**

En el proyecto final del Taller en Ciencia de Datos y Aprendizaje Automático (Especialización en Estadística, UNAL Manizales) clasifiqué 1.543 noticias en español del Spanish Fake News Corpus.

Un computador no lee: cuenta. Con TF-IDF, cada noticia se vuelve una fila de números. Cada número dice cuánto pesa una palabra en esa noticia y qué tan rara es en todo el corpus. Así quedó una matriz de 676 noticias × 10.535 palabras, con 98,8 % de ceros.

Con esa matriz comparé cinco modelos. La sorpresa está en la gráfica:

🔵 BETO, un BERT entrenado en español, sacó la mejor nota en desarrollo (86 %). Pero en prueba, con noticias de otra época (2020-2021, covid), cayó a 64 %, lo mismo que una regla que solo mira el largo del texto.
🔴 El bosque aleatorio bajó menos: 80 % → 72 %. Fue el mejor donde importa, con noticias que nunca vio.

Tres cosas que me llevo:
1️⃣ La nota de práctica engaña. Se escoge con desarrollo y la prueba se mira una sola vez.
2️⃣ Más grande no es mejor cuando los datos cambian de época. El modelo enorme memorizó; el simple aprendió estilo: las verdaderas citan cifras y atribuyen ("aseguró", "indicó"), las falsas hablan en futuro y en tono coloquial.
3️⃣ Una probabilidad no es una decisión. La convertí en tres salidas, etiquetar, mandar a un verificador o bloquear, y el costo de equivocarse bajó de 500 a 128 por cada 100 noticias.

El tablero en Streamlit deja pegar el enlace de una noticia y ver, palabra por palabra, cómo se mueve la probabilidad.

📊 Tablero: https://noticias-falsas.streamlit.app
💻 Código y cuaderno: https://github.com/sangarcialo/Especializacion_estadistica

Gracias al profesor Carlos Manuel Orrego Franco por el acompañamiento.

#CienciaDeDatos #MachineLearning #NLP #NoticiasFalsas #Estadística #UNAL
