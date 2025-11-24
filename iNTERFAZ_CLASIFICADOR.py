import tkinter as tk
from tkinter import filedialog, ttk
from tkinterdnd2 import DND_FILES, TkinterDnD
from joblib import load
from PIL import Image, ImageTk
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from funciones import preprocesar_imagen, limpiar_etiqueta

# RUTA DE LOS MODELOS
BASE = Path(__file__).resolve().parent / "dataset" / "modelos SVM KNN"
MODELOS = {
    "KNN":        BASE / "modelo_knn.pkl",
    "SVM LINEAR": BASE / "modelo_svm_linear.pkl",
    "SVM RBF":    BASE / "modelo_svm_rbf.pkl",
    "SVM POLY":   BASE / "modelo_svm_poly.pkl",
}

PCA_RUTA = BASE / "pca_model.pkl"


#CLASE CLASIFICADOR

class InterfazClasificador:
    def __init__(self, root):
        self.root = root
        self.root.title("DDE")
        self.root.geometry("1100x800")
        self.root.configure(bg="#F5F6F7")
#TITULO
        tk.Label(
            root,
            text="Detector de Vocales DDE",
            font=("Arial", 26, "bold"),
            bg="#F5F6F7",
            fg="#222"
        ).pack(pady=10)
#CONTROLES
        frame_top = tk.Frame(root, bg="#F5F6F7")
        frame_top.pack(pady=5)
        tk.Label(frame_top, text="Algoritmo:", font=("Arial", 13), bg="#F5F6F7").grid(row=0, column=0, padx=8)
        self.combo = ttk.Combobox(frame_top, values=list(MODELOS.keys()), state="readonly", width=18)
        self.combo.grid(row=0, column=1, padx=5)
        self.combo.current(0)
        ttk.Button(frame_top, text="Cargar Imagen", command=self.cargar_imagen).grid(row=0, column=2, padx=10)
        ttk.Button(frame_top, text="Identificar", command=self.identificar).grid(row=0, column=3, padx=10)

        #PRINCIPAL
        frame_main = tk.Frame(root, bg="#F5F6F7")
        frame_main.pack(fill="both", expand=True, pady=15)

        #  AREA DE IMAGEN
        self.frame_img = tk.Frame(frame_main, bg="#FFFFFF", bd=2, relief="groove")
        self.frame_img.config(width=320, height=320)
        self.frame_img.grid(row=0, column=0, padx=40)
        self.frame_img.grid_propagate(False)

        self.canvas = tk.Canvas(self.frame_img, width=320, height=320, bg="white", highlightthickness=0)
        self.canvas.pack()

        # DRAG & DROP
        self.canvas.drop_target_register(DND_FILES)
        self.canvas.dnd_bind('<<Drop>>', self.drop_file)

        self.canvas_text = self.canvas.create_text(
            160, 160,
            text="Arrastra aquí una imagen",
            fill="#888",
            font=("Arial", 14)
        )

        # RESULTADOS
        self.frame_plot = tk.Frame(frame_main, bg="#F5F6F7")
        self.frame_plot.grid(row=0, column=1, padx=30)

        self.label_pred = tk.Label(
            self.frame_plot,
            text="Predicción:",
            font=("Arial", 18, "bold"),
            fg="#0044CC",
            bg="#F5F6F7"
        )
        self.label_pred.pack(pady=10)

        # Crear figura y eje una sola vez
        self.fig, self.ax = plt.subplots(figsize=(5, 3.6), dpi=100)
        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=self.frame_plot)
        self.canvas_plot.get_tk_widget().pack()

        self.ruta_imagen = None


    # DRAG
    def drop_file(self, event):
        ruta = event.data.strip("{}")
        self.cargar_imagen_desde_ruta(ruta)

    def cargar_imagen(self):
        ruta = filedialog.askopenfilename(
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp")]
        )
        if ruta:
            self.cargar_imagen_desde_ruta(ruta)

    def cargar_imagen_desde_ruta(self, ruta):
        self.ruta_imagen = ruta

        img = Image.open(ruta).resize((320, 320))
        self.img_tk = ImageTk.PhotoImage(img)

        self.canvas.delete("all")
        self.canvas.create_image(160, 160, image=self.img_tk)

        self.label_pred.config(text="Predicción: ")


    def identificar(self):
        if not self.ruta_imagen:
            self.label_pred.config(text="Primero cargue una imagen.")
            return

        modelo_ruta = MODELOS[self.combo.get()]



        modelo = load(modelo_ruta)

        x = preprocesar_imagen(self.ruta_imagen)

        if PCA_RUTA.exists():
            pca = load(PCA_RUTA)
            x = pca.transform(x)



        pred = modelo.predict(x)[0]
        pred_limpia = pred

        self.label_pred.config(text=f"Predicción: {pred_limpia}")

        if hasattr(modelo, "predict_proba"):
            probs = modelo.predict_proba(x)[0]
            clases = modelo.classes_
            self.mostrar_grafica(clases, probs, pred_limpia)
        else:
            self.mostrar_grafica_simple(pred_limpia)
# GRAFICA DE PROBABILIDADES
    def mostrar_grafica(self, clases, probs, prediccion):

        self.ax.clear()
#Indice
        idx_max = np.argmax(probs)
        colors = ["#1f77b4" if i == idx_max else "#bbbbbb" for i in range(len(probs))]
        self.ax.bar(clases, probs, color=colors)
        self.ax.set_title("Probabilidades por clase", fontsize=14)
        self.ax.set_ylim(0, 1)
        self.ax.tick_params(axis='x', rotation=45)
        for i, p in enumerate(probs):
            self.ax.text(i, p + 0.02, f"{p:.2f}", ha="center", fontsize=8)

        self.fig.tight_layout()
        self.canvas_plot.draw()

    def mostrar_grafica_simple(self, pred):
        self.ax.clear()
        self.ax.text(0.5, 0.5, f"Pred: {pred}", fontsize=30, ha="center")
        self.ax.axis("off")
        self.canvas_plot.draw()

# INICIO
if __name__ == "__main__":
    root = TkinterDnD.Tk()
    app = InterfazClasificador(root)
    root.mainloop()
