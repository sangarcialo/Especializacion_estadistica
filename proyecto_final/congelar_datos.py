"""Congela los datos del proyecto: Spanish Fake News Corpus (Posadas-Durán y colaboradores, CC BY 4.0).

Qué hace:
  1. Baja los tres archivos originales (train, development, test) del repositorio
     jpposadas/FakeNewsCorpusSpanish, en un commit fijo, no en la rama que puede cambiar.
  2. Comprueba la huella SHA-256 de cada archivo: si la fuente cambió, se detiene.
  3. Los une en una sola tabla, igual a la que entrega descargar("noticias_falsas") del curso,
     y la guarda en datos/noticias_congeladas.csv.gz junto con datos/procedencia.json.

Uso:
    python congelar_datos.py            # crea la copia congelada si no existe
    python congelar_datos.py --forzar   # la vuelve a crear desde la fuente

El cuaderno lee la copia congelada con cargar(); si no existe, la crea primero.
"""
import argparse
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

COMMIT = "732f4870abd8d3f5ab4956fd92b040a7913614e3"   # último commit de la fuente (21 sep 2021)
BASE = f"https://raw.githubusercontent.com/jpposadas/FakeNewsCorpusSpanish/{COMMIT}/"
ARCHIVOS = {   # partición -> (archivo, huella SHA-256 esperada)
    "entrenamiento": ("train.xlsx", "b091a8fa842ea4c2c9b9c28fe0ed28d6ed8da797ced282c5a4dcd71af2e3c67a"),
    "desarrollo": ("development.xlsx", "5a894152170242cb07248d264157b4d3884d86ef42e5ba22e5a6a638787dce57"),
    "prueba": ("test.xlsx", "11e38355804f86cfac3aeddcb78208cb175d369831f551f9d8fe49353c582763"),
}
COLUMNAS = ["id", "category", "topic", "source", "headline", "text", "link"]
CARPETA = Path(__file__).resolve().parent / "datos"
CONGELADO = CARPETA / "noticias_congeladas.csv.gz"
PROCEDENCIA = CARPETA / "procedencia.json"


def congelar(forzar: bool = False) -> Path:
    """Baja, verifica y guarda el corpus. Devuelve la ruta de la copia congelada."""
    if CONGELADO.exists() and not forzar:
        print(f"Ya existe {CONGELADO.name}; no la toco (usa --forzar para rehacerla).")
        return CONGELADO
    partes, registro = [], {}
    for particion, (archivo, esperada) in ARCHIVOS.items():
        contenido = requests.get(BASE + archivo, timeout=120).content
        huella = hashlib.sha256(contenido).hexdigest()
        if huella != esperada:
            raise ValueError(f"{archivo}: la huella SHA-256 cambió ({huella}). La fuente no es la congelada.")
        tabla = pd.read_excel(io.BytesIO(contenido))
        tabla.columns = [c.lower() for c in tabla.columns]          # prueba viene en mayúsculas
        tabla = tabla.rename(columns={"topics": "topic"})           # y llama TOPICS al tema
        if list(tabla.columns) != COLUMNAS:
            raise ValueError(f"{archivo}: columnas inesperadas {list(tabla.columns)}")
        partes.append(tabla.assign(particion=particion))
        registro[particion] = {"archivo": archivo, "url": BASE + archivo, "sha256": huella, "filas": len(tabla)}
        print(f"{archivo}: {len(tabla)} noticias, SHA-256 verificado")
    completo = pd.concat(partes, ignore_index=True)[["particion"] + COLUMNAS]
    CARPETA.mkdir(exist_ok=True)
    completo.to_csv(CONGELADO, index=False)
    PROCEDENCIA.write_text(json.dumps({
        "fuente": "Posadas-Durán y colaboradores, Spanish Fake News Corpus",
        "repositorio": "https://github.com/jpposadas/FakeNewsCorpusSpanish",
        "commit": COMMIT, "licencia": "CC BY 4.0",
        "congelado_el": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archivos": registro, "filas_total": len(completo),
        "md5_tabla": hashlib.md5(pd.read_csv(CONGELADO).to_csv(index=False).encode()).hexdigest(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Listo: {len(completo)} noticias en {CONGELADO}")
    return CONGELADO


def cargar() -> pd.DataFrame:
    """Lee la copia congelada (la crea si no existe) y comprueba que no la hayan cambiado."""
    if not CONGELADO.exists():
        congelar()
    tabla = pd.read_csv(CONGELADO)
    if PROCEDENCIA.exists():
        esperado = json.loads(PROCEDENCIA.read_text(encoding="utf-8"))["md5_tabla"]
        if hashlib.md5(tabla.to_csv(index=False).encode()).hexdigest() != esperado:
            raise ValueError("La copia congelada no coincide con procedencia.json: alguien la cambió.")
    print(f"Datos congelados: {len(tabla)} noticias (commit {COMMIT[:7]} de jpposadas/FakeNewsCorpusSpanish)")
    return tabla


if __name__ == "__main__":
    opciones = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    opciones.add_argument("--forzar", action="store_true", help="vuelve a bajar y a guardar los datos")
    congelar(opciones.parse_args().forzar)
