"""Demo del modelo de churn. Se lanza con: streamlit run app.py"""
import random
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import predict as p

st.set_page_config(page_title="Telco Churn", layout="wide")

RUTA_X, RUTA_Y = Path("data/X_test.csv"), Path("data/y_test.csv")
HAY_TEST = RUTA_X.exists() and RUTA_Y.exists()


@st.cache_resource
def artefactos():
    return p.cargar_artefactos()


@st.cache_data
def cargar_test():
    X = pd.read_csv(RUTA_X)
    y = pd.read_csv(RUTA_Y).squeeze()
    return X, y


try:
    modelo, umbral, columnas = artefactos()
except FileNotFoundError as e:
    st.error(f"{e}. Corre el notebook 05 y deja los archivos .pkl en la carpeta models/.")
    st.stop()


ETIQUETAS = {
    "SeniorCitizen": "Adulto mayor", "Partner": "Tiene pareja", "Dependents": "Tiene dependientes",
    "tenure": "Antigüedad (meses)", "PhoneService": "Servicio telefónico",
    "PaperlessBilling": "Facturación sin papel", "TotalCharges": "Cargo total acumulado",
    "MultipleLines_Yes": "Líneas múltiples", "InternetService_Fiber optic": "Internet de fibra óptica",
    "InternetService_No": "Sin internet", "OnlineSecurity_Yes": "Seguridad en línea",
    "OnlineBackup_Yes": "Respaldo en línea", "DeviceProtection_Yes": "Protección de dispositivos",
    "TechSupport_Yes": "Soporte técnico", "StreamingTV_Yes": "Streaming de TV",
    "StreamingMovies_Yes": "Streaming de películas", "Contract_One year": "Contrato de un año",
    "Contract_Two year": "Contrato de dos años",
    "PaymentMethod_Credit card (automatic)": "Pago con tarjeta",
    "PaymentMethod_Electronic check": "Pago con cheque electrónico",
    "PaymentMethod_Mailed check": "Pago con cheque por correo",
    "tenure_nuevo": "Cliente nuevo (6 meses o menos)", "tenure_leal": "Cliente de 24 meses o más",
}


def grafica_aportes(aportes):
    top = pd.concat([aportes.head(4), aportes.tail(4)]).drop_duplicates()
    top = top[top.abs() > 1e-9].sort_values(ascending=False)
    df = pd.DataFrame({"variable": [ETIQUETAS.get(k, k) for k in top.index], "aporte": top.values})
    df["efecto"] = df["aporte"].apply(lambda v: "Sube el riesgo" if v > 0 else "Baja el riesgo")
    return (alt.Chart(df).mark_bar()
            .encode(x=alt.X("aporte:Q", title=None),
                    y=alt.Y("variable:N", sort=None, title=None, axis=alt.Axis(labelLimit=300)),
                    color=alt.Color("efecto:N", legend=alt.Legend(title=None, orient="bottom"),
                                    scale=alt.Scale(domain=["Sube el riesgo", "Baja el riesgo"],
                                                    range=["#c0504d", "#4f81bd"])),
                    tooltip=["variable", "efecto", alt.Tooltip("aporte:Q", format=".2f")])
            .properties(height=280))


def agregar_derivadas(X):
    X = X.copy()
    X["tenure_nuevo"] = (X["tenure"] <= p.CORTE_NUEVO).astype(int)
    X["tenure_leal"] = (X["tenure"] >= p.CORTE_LEAL).astype(int)
    return X


def mostrar_resultado(X, real=None):
    """Muestra el score, la decisión y las variables que más pesan. real es 1/0 si se sabe qué pasó."""
    score, alto = p.puntuar(modelo, X, umbral)
    if alto:
        st.error(f"Riesgo alto: score {score:.2f}, por encima del umbral de {umbral:.2f}. Entraría en la lista de contacto.")
    else:
        st.success(f"Riesgo bajo: score {score:.2f}, por debajo del umbral de {umbral:.2f}.")
    st.progress(min(score, 1.0))
    if real is not None:
        acierto = (real == 1) == alto
        st.info(f"En los datos, este cliente {'canceló' if real == 1 else 'se quedó'}. "
                f"El modelo {'acertó' if acierto else 'falló'} con él.")
    st.caption("El score ordena clientes, pero no es la probabilidad real de cancelar (class_weight='balanced' la infla).")
    st.markdown("Qué empuja el score")
    st.caption("Las variables de sí/no se miden contra no tenerlas (o contra la categoría base, como el contrato "
               "mes a mes). La antigüedad y el cargo total se miden contra el promedio.")
    st.altair_chart(grafica_aportes(p.contribuciones(modelo, X)))


st.title("Predicción de churn en Telco")
st.caption("Regresión logística entrenada con el dataset IBM Telco. Muestra asociaciones, no causas.")

tab_cliente, tab_umbral = st.tabs(["Evaluar un cliente", "Simulador de campaña"])

# ---------------------------------------------------------------- Tab 1
with tab_cliente:
    modos = ["Cliente real del conjunto de test", "Capturar un cliente"] if HAY_TEST else ["Capturar un cliente"]
    modo = st.radio("¿Qué cliente quieres evaluar?", modos, horizontal=True)
    col_in, col_out = st.columns([1, 1.1], gap="large")

    # clientes reales del test (el 20% que el modelo no vio al entrenar)
    if modo.startswith("Cliente real"):
        Xt, yt = cargar_test()
        with col_in:
            st.subheader("Cliente del test")
            solo_churn = st.checkbox("Solo clientes que cancelaron")
            opciones = list(yt.index[yt == 1]) if solo_churn else list(yt.index)
            if st.session_state.get("idx_real") not in opciones:
                st.session_state["idx_real"] = opciones[0]
            st.button("Elegir uno al azar",
                      on_click=lambda: st.session_state.update(idx_real=random.choice(opciones)))
            idx = st.selectbox("Número de cliente", opciones, key="idx_real")
            fila = Xt.loc[idx]
            st.table(pd.Series({k: str(v) for k, v in p.describir(fila).items()}, name="Dato"))
        X = agregar_derivadas(Xt.loc[[idx]])[columnas]
        with col_out:
            st.subheader("Resultado")
            mostrar_resultado(X, real=int(yt.loc[idx]))

    # cliente capturado a mano
    else:
        with col_in:
            st.subheader("Datos del cliente")
            a, b = st.columns(2)
            tenure = a.slider("Meses como cliente", 0, 72, 3)
            mensual = b.number_input("Cargo mensual", 18.0, 120.0, 70.0, step=0.5,
                                     help="El modelo no lo usa directo, solo sirve para estimar el cargo total.")
            contrato = a.selectbox("Contrato", ["Month-to-month", "One year", "Two year"])
            pago = b.selectbox("Método de pago", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)", "Credit card (automatic)"])
            internet = a.selectbox("Internet", ["Fiber optic", "DSL", "No"])
            telefono = b.selectbox("Servicio telefónico", ["Yes", "No"])
            lineas = a.selectbox("Líneas múltiples", ["No", "Yes"], disabled=telefono == "No")
            sin_papel = b.selectbox("Facturación sin papel", ["Yes", "No"])
            st.markdown("Servicios adicionales")
            servicios = {}
            cols = st.columns(3)
            for i, s in enumerate(p.SERVICIOS):
                servicios[s] = cols[i % 3].checkbox(s, value=False, disabled=internet == "No")
            c1, c2, c3 = st.columns(3)
            mayor = c1.checkbox("Adulto mayor")
            pareja = c2.checkbox("Tiene pareja")
            dependientes = c3.checkbox("Tiene dependientes")
        cliente = dict(
            SeniorCitizen=int(mayor), Partner="Yes" if pareja else "No",
            Dependents="Yes" if dependientes else "No", PhoneService=telefono,
            PaperlessBilling=sin_papel, tenure=tenure, MultipleLines=lineas, InternetService=internet,
            Contract=contrato, PaymentMethod=pago, MonthlyCharges=mensual,
            **{s: "Yes" if v else "No" for s, v in servicios.items()},
        )
        X = p.construir_fila(cliente, columnas)
        with col_out:
            st.subheader("Resultado")
            st.caption("Cliente de ejemplo capturado a mano, no es del dataset.")
            mostrar_resultado(X)
            st.caption(f"TotalCharges se estimó como meses × cargo mensual ({tenure * mensual:,.0f}). "
                       "Por eso el cargo mensual casi no mueve el score.")

# ---------------------------------------------------------------- Tab 2
with tab_umbral:
    st.subheader("¿A cuántos conviene contactar?")
    st.write("Costo, valor y tasa de éxito son supuestos, no datos de una empresa. Muévelos y mira cómo cambia el mejor umbral en test.")
    if not HAY_TEST:
        st.info("Para activar el simulador falta data/X_test.csv y data/y_test.csv (los genera el notebook 04).")
    else:
        s1, s2, s3 = st.columns(3)
        costo = s1.slider("Costo de contactar a un cliente", 1, 60, 15)
        valor = s2.slider("Valor de retener a un cliente", 50, 800, 300, step=10)
        exito = s3.slider("Éxito de la campaña", 0.05, 0.9, 0.30, step=0.05)

        Xt, yt = cargar_test()
        proba = modelo.predict_proba(agregar_derivadas(Xt)[columnas])[:, 1]
        grid = [i / 100 for i in range(5, 96)]
        u = p.utilidad_en_test(proba, yt, grid, costo, valor, exito)
        mejor = u.loc[u["utilidad"].idxmax()]
        todos = p.utilidad_en_test(proba, yt, [0.0], costo, valor, exito).iloc[0]["utilidad"]
        actual = u.iloc[(u["umbral"] - umbral).abs().argmin()]

        m1, m2, m3 = st.columns(3)
        m1.metric("Mejor umbral con estos supuestos", f"{mejor['umbral']:.2f}",
                  f"{int(mejor['contactados'])} contactados")
        m2.metric("Utilidad con ese umbral", f"{mejor['utilidad']:,.0f}",
                  f"{mejor['utilidad'] - todos:,.0f} vs contactar a todos")
        m3.metric(f"Utilidad con el umbral guardado ({umbral:.2f})", f"{actual['utilidad']:,.0f}")
        if mejor["utilidad"] <= 0:
            st.warning("Con estos supuestos no conviene contactar a nadie.")
        st.line_chart(u.set_index("umbral")["utilidad"])
        st.caption(f"Evaluado en {len(yt):,} clientes de test. Contactar a todos deja {todos:,.0f}.")
        st.caption("El mejor umbral se busca sobre test, así que sale algo optimista. El guardado "
                   "se eligió con train en el notebook 05.")
