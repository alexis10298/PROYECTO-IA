import time
import os
from joblib import dump
from pathlib import Path
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

from funciones import cargar_dataset, CLASES


print(" Cargando dataset")
X, y = cargar_dataset("dataset")
print(f"Dataset cargado: {len(X)} imágenes, {len(CLASES)} clases\n")

#   PCA

pca = PCA(n_components=400)
X_pca = pca.fit_transform(X)

#   DIVIDIR DATOS
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.20, random_state=42, stratify=y
)

#CARPETA DE MODELOS

BASE = Path("dataset/modelos SVM KNN")
os.makedirs(BASE, exist_ok=True)

dump(pca, BASE / "pca_model.pkl")


#MATRIZ DE CONFUSIÓN
def matriz_conf(modelo_nombre, y_real, y_pred):
    cm = confusion_matrix(y_real, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASES,
        yticklabels=CLASES
    )
    plt.title(f"Matriz de Confusión - {modelo_nombre}")
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.show()


#KNN

print("Entrenando modelo KNN")

start_knn = time.time()
knn = KNeighborsClassifier(n_neighbors=7, weights="distance")
knn.fit(X_train, y_train)
end_knn = time.time()

print(f"Tiempo entrenamiento KNN: {end_knn - start_knn:.2f} segundos")

y_pred_knn = knn.predict(X_test)
print("\nReporte KNN:")
print(classification_report(y_test, y_pred_knn))

matriz_conf("KNN", y_test, y_pred_knn)

dump(knn, BASE / "modelo_knn.pkl")
print("Modelo KNN guardado\n")


#LINEAR

print("Entrenando SVM linear")

start_linear = time.time()
svm_linear = SVC(kernel="linear", C=1, probability=True, max_iter=3000)
svm_linear.fit(X_train, y_train)
end_linear = time.time()

print(f"Tiempo entrenamiento SVM linear: {end_linear - start_linear:.2f} segundos")

y_pred_linear = svm_linear.predict(X_test)
print("\nReporte SVM Linear:")
print(classification_report(y_test, y_pred_linear))

matriz_conf("SVM LINEAR", y_test, y_pred_linear)

dump(svm_linear, BASE / "modelo_svm_linear.pkl")
print("Modelo SVM LINEAR guardado\n")


#RBF

print("Entrenando SVM rbf")

start_rbf = time.time()
svm_rbf = SVC(kernel="rbf", C=3, gamma="scale", probability=True)
svm_rbf.fit(X_train, y_train)
end_rbf = time.time()

print(f"Tiempo entrenamiento SVM RBF: {end_rbf - start_rbf:.2f} segundos")
y_pred_rbf = svm_rbf.predict(X_test)
print("\nReporte SVM RBF:")
print(classification_report(y_test, y_pred_rbf))
matriz_conf("SVM RBF", y_test, y_pred_rbf)
dump(svm_rbf, BASE / "modelo_svm_rbf.pkl")
print("Modelo SVM RBF guardado\n")


#POLY

print("Entrenando SVM poly")
start_poly = time.time()
svm_poly = SVC(kernel="poly", degree=3, C=3, gamma="scale", probability=True)
svm_poly.fit(X_train, y_train)
end_poly = time.time()
print(f"Tiempo entrenamiento SVM POLY: {end_poly - start_poly:.2f} segundos")
y_pred_poly = svm_poly.predict(X_test)
print("\nReporte SVM POLY:")
print(classification_report(y_test, y_pred_poly))
matriz_conf("SVM POLY", y_test, y_pred_poly)
dump(svm_poly, BASE / "modelo_svm_poly.pkl")
print("\nENTRENAMIENTO COMPLETO")
print("Modelos guardados")
