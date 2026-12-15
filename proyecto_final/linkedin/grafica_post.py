"""Gráfica propia del post de LinkedIn: exactitud en desarrollo y en prueba de los cinco modelos.
Cifras del cuaderno p06_noticias_falsas.ipynb (desarrollo 291 noticias; prueba 572, de 2020-2021)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELOS = {  # nombre: (desarrollo, prueba)
    "Línea base (largo del texto)": (59.8, 63.8),
    "Naive Bayes": (73.5, 63.1),
    "Regresión logística": (74.6, 65.4),
    "Bosque aleatorio": (80.4, 71.9),
    "BETO (BERT en español)": (86.3, 64.0),
}
ROJO, AZUL, GRIS, TINTA, TINTA2 = "#C8102E", "#1668A8", "#C3C9D0", "#1F2328", "#5A626C"
COLOR = {"Bosque aleatorio": ROJO, "BETO (BERT en español)": AZUL}
plt.rcParams.update({"font.family": "Calibri"})

fig, ax = plt.subplots(figsize=(6, 6.6), dpi=200)
fig.subplots_adjust(left=0.08, right=0.62, top=0.80, bottom=0.13)
for nombre, (d, p) in MODELOS.items():
    color = COLOR.get(nombre, GRIS)
    destacado = nombre in COLOR
    ax.plot([0, 1], [d, p], color=color, lw=2.6 if destacado else 1.6, zorder=3 if destacado else 2, solid_capstyle="round")
    ax.scatter([0, 1], [d, p], s=70 if destacado else 34, color=color, edgecolor="white", lw=2, zorder=4)
    ax.text(-0.05, d, f"{d:.1f} %".replace(".", ","), ha="right", va="center", fontsize=10 if destacado else 9,
            color=TINTA if destacado else TINTA2, fontweight="bold" if destacado else "normal")
desplaz = {"Regresión logística": 1.7, "BETO (BERT en español)": 0.3, "Línea base (largo del texto)": -1.3, "Naive Bayes": -2.7}
for nombre, (d, p) in MODELOS.items():
    destacado = nombre in COLOR
    y = p + desplaz.get(nombre, 0)
    if abs(y - p) > 0.5:
        ax.plot([1.015, 1.05], [p, y], color=GRIS, lw=0.8, clip_on=False)
    ax.text(1.06, y, f"{p:.1f} %  {nombre}".replace(".", ","), ha="left", va="center", fontsize=10.5 if destacado else 9,
            color=TINTA if destacado else TINTA2, fontweight="bold" if destacado else "normal", clip_on=False)
ax.set_xlim(-0.35, 1)
ax.set_ylim(57, 89)
ax.set_xticks([0, 1], ["Desarrollo\n(la nota de práctica)", "Prueba\n(otra época: covid)"], fontsize=10, color=TINTA)
ax.set_yticks([])
for lado in ["left", "right", "top"]:
    ax.spines[lado].set_visible(False)
ax.spines["bottom"].set_color(GRIS)
ax.tick_params(length=0)
fig.text(0.04, 0.95, "El modelo más grande no fue el que mejor generalizó", fontsize=15, fontweight="bold", color=TINTA)
fig.text(0.04, 0.905, "Exactitud al clasificar noticias en español como verdaderas o falsas", fontsize=10.5, color=TINTA2)
fig.text(0.04, 0.87, "BETO saca la mejor nota de práctica y se cae en el examen; el bosque aleatorio aguanta.",
         fontsize=10.5, color=TINTA2)
fig.text(0.04, 0.025, "Datos: Spanish Fake News Corpus (Posadas-Durán y col., CC BY 4.0). Prueba: 572 noticias de 2020-2021.",
         fontsize=7.5, color=TINTA2)
fig.savefig("grafica_post.png", facecolor="white")
