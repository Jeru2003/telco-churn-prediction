"""Funciones para puntuar un cliente con el modelo del notebook 05 (las usa app.py)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

CORTE_NUEVO, CORTE_LEAL = 6, 24  # los mismos cortes del notebook 05

# columnas que espera el modelo; si existe columnas_modelo.pkl se usa ese orden
COLUMNAS_POR_DEFECTO = [
    "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService", "PaperlessBilling",
    "TotalCharges", "MultipleLines_Yes", "InternetService_Fiber optic", "InternetService_No",
    "OnlineSecurity_Yes", "OnlineBackup_Yes", "DeviceProtection_Yes", "TechSupport_Yes",
    "StreamingTV_Yes", "StreamingMovies_Yes", "Contract_One year", "Contract_Two year",
    "PaymentMethod_Credit card (automatic)", "PaymentMethod_Electronic check",
    "PaymentMethod_Mailed check", "tenure_nuevo", "tenure_leal",
]

SERVICIOS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
             "StreamingTV", "StreamingMovies"]


def _buscar(nombre):
    for carpeta in (Path("models"), Path(".")):
        ruta = carpeta / nombre
        if ruta.exists():
            return ruta
    raise FileNotFoundError(f"No encuentro {nombre} (lo busqué en models/ y en la carpeta actual)")


def cargar_artefactos():
    modelo = joblib.load(_buscar("modelo_final.pkl"))
    umbral = float(joblib.load(_buscar("umbral_final.pkl")))
    try:
        columnas = list(joblib.load(_buscar("columnas_modelo.pkl")))
    except FileNotFoundError:
        columnas = COLUMNAS_POR_DEFECTO
    return modelo, umbral, columnas


def construir_fila(c, columnas=None):
    """Arma la fila que espera el modelo a partir de los datos del cliente (como vienen en el CSV original).
    Si no viene TotalCharges se estima como MonthlyCharges * tenure."""
    columnas = columnas or COLUMNAS_POR_DEFECTO
    yes = lambda k: int(c[k] == "Yes")
    tenure = int(c["tenure"])
    total = c.get("TotalCharges")
    if total is None:
        total = tenure * float(c["MonthlyCharges"])

    internet = c["InternetService"]
    fila = {
        "SeniorCitizen": int(c["SeniorCitizen"]),
        "Partner": yes("Partner"),
        "Dependents": yes("Dependents"),
        "tenure": tenure,
        "PhoneService": yes("PhoneService"),
        "PaperlessBilling": yes("PaperlessBilling"),
        "TotalCharges": float(total),
        "MultipleLines_Yes": int(c["PhoneService"] == "Yes" and c["MultipleLines"] == "Yes"),
        "InternetService_Fiber optic": int(internet == "Fiber optic"),
        "InternetService_No": int(internet == "No"),
        "Contract_One year": int(c["Contract"] == "One year"),
        "Contract_Two year": int(c["Contract"] == "Two year"),
        "PaymentMethod_Credit card (automatic)": int(c["PaymentMethod"] == "Credit card (automatic)"),
        "PaymentMethod_Electronic check": int(c["PaymentMethod"] == "Electronic check"),
        "PaymentMethod_Mailed check": int(c["PaymentMethod"] == "Mailed check"),
        "tenure_nuevo": int(tenure <= CORTE_NUEVO),
        "tenure_leal": int(tenure >= CORTE_LEAL),
    }
    for s in SERVICIOS:  # sin internet no hay servicios activos
        fila[f"{s}_Yes"] = 0 if internet == "No" else yes(s)
    return pd.DataFrame([fila])[columnas]


def puntuar(modelo, X, umbral):
    """Devuelve el score y si pasa el umbral. El score ordena, no es una probabilidad real."""
    score = float(modelo.predict_proba(X)[0, 1])
    return score, score >= umbral


def contribuciones(modelo, X):
    """Cuánto aporta cada variable al score de este cliente (coeficiente por valor escalado)."""
    prep, clf = modelo[:-1], modelo[-1]
    Xt = prep.transform(X)
    nombres = list(prep.get_feature_names_out())
    aportes = np.asarray(clf.coef_[0]) * np.asarray(Xt)[0]
    return pd.Series(aportes, index=nombres).sort_values()


def utilidad_en_test(proba, y, umbrales, costo, valor, exito):
    """Utilidad por umbral: cada acierto deja exito*valor - costo y cada falsa alarma cuesta costo."""
    y = np.asarray(y)
    filas = []
    for t in umbrales:
        marca = proba >= t
        tp = int((marca & (y == 1)).sum())
        fp = int((marca & (y == 0)).sum())
        filas.append({"umbral": t, "contactados": tp + fp, "utilidad": tp * (exito * valor - costo) - fp * costo})
    return pd.DataFrame(filas)


def describir(fila):
    """Describe un cliente con palabras, a partir de una fila codificada de X_test.csv."""
    g = lambda k, d=0: fila[k] if k in fila.index else d
    contrato = "Dos años" if g("Contract_Two year") else "Un año" if g("Contract_One year") else "Mes a mes"
    internet = "Sin internet" if g("InternetService_No") else "Fibra óptica" if g("InternetService_Fiber optic") else "DSL"
    pago = ("Cheque electrónico" if g("PaymentMethod_Electronic check") else
            "Cheque por correo" if g("PaymentMethod_Mailed check") else
            "Tarjeta (automático)" if g("PaymentMethod_Credit card (automatic)") else "Transferencia (automático)")
    extras = [s for s in SERVICIOS if g(f"{s}_Yes")]
    datos = {
        "Meses como cliente": str(int(g("tenure"))),
        "Contrato": contrato,
        "Internet": internet,
        "Método de pago": pago,
        "Facturación sin papel": "Sí" if g("PaperlessBilling") else "No",
        "Servicios adicionales": ", ".join(extras) if extras else "Ninguno",
        "Adulto mayor": "Sí" if g("SeniorCitizen") else "No",
        "Pareja / dependientes": f"{'Sí' if g('Partner') else 'No'} / {'Sí' if g('Dependents') else 'No'}",
    }
    if "MonthlyCharges" in fila.index:
        datos["Cargo mensual"] = f"{float(fila['MonthlyCharges']):,.2f}"
    return datos


if __name__ == "__main__":
    # prueba rápida: python predict.py
    ejemplo = dict(SeniorCitizen=0, Partner="No", Dependents="No", PhoneService="Yes",
                   PaperlessBilling="Yes", tenure=2, MultipleLines="No", InternetService="Fiber optic",
                   OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
                   StreamingTV="No", StreamingMovies="No", Contract="Month-to-month",
                   PaymentMethod="Electronic check", MonthlyCharges=70.70)
    modelo, umbral, columnas = cargar_artefactos()
    X = construir_fila(ejemplo, columnas)
    score, alto = puntuar(modelo, X, umbral)
    print(f"Score: {score:.2f} | umbral: {umbral:.2f} | riesgo alto: {alto}")
