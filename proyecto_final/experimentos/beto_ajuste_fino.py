"""Ajuste fino de BETO (dccuchile/bert-base-spanish-wwm-cased) para clasificar noticias falsas, con pausa y reanudación.

Entrena con el archivo de entrenamiento y, al final de cada época:
  1. evalúa en desarrollo e imprime la exactitud;
  2. guarda las probabilidades de desarrollo y de prueba de esa época en el archivo de resultados (.npz),
     que es lo que lee el cuaderno p06_experimentos.ipynb (allí la época se escoge solo con desarrollo);
  3. guarda un punto de control (pesos, optimizador, programación del ritmo de aprendizaje y semillas).

Para PAUSAR: detén el proceso (Ctrl+C o cerrando la terminal). Se pierde solo la época que iba a medias.
Para REANUDAR: vuelve a correr exactamente el mismo comando; arranca después de la última época guardada.

Uso (desde la carpeta experimentos/):
    python beto_ajuste_fino.py --epocas 5
Opciones:
    --epocas 5          número total de épocas (define la programación del ritmo de aprendizaje: no lo cambies a mitad)
    --largo 256         tokens por noticia (BERT admite hasta 512; más largo = más lento)
    --salida cache/beto_ajuste_fino.npz
    --corpus cache/corpus.csv.gz   (lo escribe el cuaderno al ejecutarse)
    --control cache/punto_de_control
    --hilos 10          hilos de CPU para PyTorch

En una CPU de 12 núcleos cada época tarda unos 27 minutos con --largo 256 (evaluación incluida).
El punto de control ocupa cerca de 1,3 GB y se reemplaza en cada época.
"""
import argparse
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

warnings.filterwarnings("ignore")
NOMBRE = "dccuchile/bert-base-spanish-wwm-cased"

arg = argparse.ArgumentParser(description="Ajuste fino de BETO con pausa y reanudación")
arg.add_argument("--epocas", type=int, default=5)
arg.add_argument("--largo", type=int, default=256)
arg.add_argument("--salida", default="cache/beto_ajuste_fino.npz")
arg.add_argument("--corpus", default="cache/corpus.csv.gz")
arg.add_argument("--control", default="cache/punto_de_control")
arg.add_argument("--hilos", type=int, default=10)
a = arg.parse_args()
torch.set_num_threads(a.hilos)
control = Path(a.control)
estado_ruta = control / "estado.pt"

# ---------------------------------------------------------------- datos
c = pd.read_csv(a.corpus)
textos = c.text.str.replace("*NUMBER*", "0", regex=False).str.replace("*URL*", "enlace", regex=False).tolist()
y = c.falsa.values
partes = {p: np.where(c.particion.values == p)[0] for p in ["entrenamiento", "desarrollo", "prueba"]}
tok = AutoTokenizer.from_pretrained(NOMBRE)


def tensores(idx):
    enc = tok([textos[i] for i in idx], truncation=True, max_length=a.largo, padding="max_length", return_tensors="pt")
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(y[idx]))


datos_entrena = tensores(partes["entrenamiento"])
evaluar = {p: DataLoader(tensores(partes[p]), batch_size=16) for p in ["desarrollo", "prueba"]}
lotes_por_epoca = (len(datos_entrena) + 7) // 8

# ---------------------------------------------------------------- modelo: nuevo o desde el punto de control
reanuda = estado_ruta.exists()
modelo = AutoModelForSequenceClassification.from_pretrained(control if reanuda else NOMBRE, num_labels=2)
opt = torch.optim.AdamW(modelo.parameters(), lr=3e-5, weight_decay=0.01)
pasos = lotes_por_epoca * a.epocas
plan = get_linear_schedule_with_warmup(opt, int(0.1 * pasos), pasos)
resultados, primera = {}, 1
if reanuda:
    estado = torch.load(estado_ruta, weights_only=False)
    if estado["epocas_total"] != a.epocas or estado["largo"] != a.largo:
        raise SystemExit(f"El punto de control es de --epocas {estado['epocas_total']} --largo {estado['largo']}: "
                         "usa los mismos valores, o borra la carpeta del punto de control para empezar de cero.")
    opt.load_state_dict(estado["optimizador"]); plan.load_state_dict(estado["plan"])
    random.setstate(estado["rng_python"]); np.random.set_state(estado["rng_numpy"]); torch.set_rng_state(estado["rng_torch"])
    primera = estado["epoca"] + 1
    if Path(a.salida).exists():
        resultados = {k: v for k, v in np.load(a.salida).items() if not k.startswith("idx_")}
    print(f"Reanudo desde el punto de control: ya hay {estado['epoca']} época(s); sigo con la {primera}.")
else:
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    print("Empiezo de cero.")
if primera > a.epocas:
    raise SystemExit("Ya están todas las épocas pedidas. Nada que hacer.")


def probabilidades(cargador):
    modelo.eval(); salida = []
    with torch.no_grad():
        for ids, mask, _ in cargador:
            salida.append(torch.softmax(modelo(input_ids=ids, attention_mask=mask).logits, -1)[:, 1].numpy())
    modelo.train()
    return np.concatenate(salida)


t0 = time.time()
modelo.train()
for epoca in range(primera, a.epocas + 1):
    # el orden de los lotes depende de la época, así es igual si se entrena seguido o con pausas
    entrena = DataLoader(datos_entrena, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(42 + epoca))
    perdida = 0
    for k, (ids, mask, etiqueta) in enumerate(entrena):
        out = modelo(input_ids=ids, attention_mask=mask, labels=etiqueta)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step(); plan.step(); opt.zero_grad()
        perdida += out.loss.item()
        if k % 20 == 0:
            print(f"época {epoca} lote {k}/{lotes_por_epoca} pérdida {perdida / (k + 1):.3f} ({time.time() - t0:.0f}s)", flush=True)
    p_dev, p_prueba = probabilidades(evaluar["desarrollo"]), probabilidades(evaluar["prueba"])
    resultados[f"desarrollo_{epoca}"], resultados[f"prueba_{epoca}"] = p_dev, p_prueba
    np.savez(a.salida, **resultados, idx_desarrollo=partes["desarrollo"], idx_prueba=partes["prueba"])
    control.mkdir(parents=True, exist_ok=True)
    modelo.save_pretrained(control)
    torch.save({"epoca": epoca, "epocas_total": a.epocas, "largo": a.largo, "optimizador": opt.state_dict(),
                "plan": plan.state_dict(), "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state()}, estado_ruta)
    acierto = ((p_dev >= 0.5) == y[partes["desarrollo"]]).mean() * 100
    print(f"== época {epoca}: acierto en desarrollo {acierto:.1f} % · punto de control guardado ({time.time() - t0:.0f}s)", flush=True)
print("Listo: todas las épocas terminadas.")
