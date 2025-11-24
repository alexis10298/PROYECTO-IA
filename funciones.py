import os
from pathlib import Path
import numpy as np
from PIL import Image


#Lista
CLASES = [
    "a_", "e_", "i_", "o_", "u_",
    "A", "E", "I", "O", "U"
]


def cargar_dataset(base_dir, img_size=(28, 28)):
    base_path = Path(base_dir)

    X = []
    y = []

    for clase in CLASES:
        carpeta = base_path / clase

        if not carpeta.exists():
            print(f"Carpeta no encontrada: {carpeta}")
            continue

        for archivo in os.listdir(carpeta):
            if archivo.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):

                ruta = carpeta / archivo
                img = Image.open(ruta).convert("L")
                img = img.resize(img_size)

                arr = np.array(img) / 255.0
                X.append(arr.flatten())
                y.append(clase)

    return np.array(X), np.array(y)


def preprocesar_imagen(ruta):
    img = Image.open(ruta).convert("L")   # blanco y negro
    img = img.resize((28, 28))
    img = np.array(img)

#INVERTIR COLORES
   # img = 255 - img

    img = img.reshape(1, -1)
    img = img.astype("float32") / 255.0
    return img


def limpiar_etiqueta(etiqueta):

    if etiqueta.endswith(""):
        return etiqueta[0].upper()

    if etiqueta.endswith(""):
        return etiqueta[0].lower()

    return etiqueta
