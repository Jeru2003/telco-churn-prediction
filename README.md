![Proyecto de predicción de Customer Churn](imagenes/chrn1.png)

# Predicción de Customer Churn

Proyecto de análisis de datos con el dataset IBM Telco Customer Churn (7,043 clientes de una empresa de telecomunicaciones). Quise responder una pregunta de negocio: quién se va a cancelar y a quién conviene contactar primero.

Reportes con código, gráficas y resultados: https://jeru2003.github.io/telco-churn-prediction/

## En resumen

Cancela poco más de 1 de cada 4 clientes (26.5%). Los que más se van son los clientes nuevos y los que tienen contrato mes a mes con fibra óptica. Con eso armé un modelo que, en datos que nunca vio, detecta a 9 de cada 10 clientes que se van. Falla en el otro lado: de los clientes que marca, solo 45 de cada 100 se iba. Ese costo lo pesé con supuestos propios de lo que cuesta contactar y de lo que vale retener, y con ellos contactar según el modelo deja 53% más de utilidad que contactar a todos.

| Recall en test | ROC-AUC en test | Utilidad frente a contactar a todos (costos supuestos) | Churn en el 10% de mayor riesgo |
|:---:|:---:|:---:|:---:|
| 0.90 | 0.846 | 19,140 contra 12,525 | 75% |

## Preguntas que respondí

| Pregunta | Respuesta | Notebook |
|---|---|---|
| ¿El tipo de contrato influye en el churn? | Sí. Cancela el 42.7% con mes a mes, el 11.3% con un año y el 2.8% con dos años | 01, 02 |
| ¿Qué pasa según el tipo de internet? | Fibra óptica cancela el 41.9% y DSL el 19.0%. Sin internet casi no cancelan (7.4%). El precio solo no lo explica | 01, 02 |
| ¿Cuándo se van los clientes? | Al inicio: cancela el 52.9% de los de 0 a 6 meses y el 9.5% de los de más de 4 años | 01, 02 |
| ¿Los servicios adicionales ayudan a retener? | Parece que sí. Sin seguridad en línea o soporte técnico cancela cerca del 42%; con ellos, cerca del 15% | 02 |
| ¿Cómo es el cliente con mayor riesgo? | Mes a mes, fibra óptica, sin seguridad en línea, sin soporte técnico y 6 meses o menos: 532 clientes (7.6%) y cancela el 76.9% | 02 |
| ¿Algún modelo supera a la regresión logística? | No de forma demostrable (validación cruzada 5x5, los intervalos cruzan el cero). Me quedé con ella porque puedo explicarla | 05 |
| ¿Qué umbral uso en vez de 0.5? | El F1 máximo está en 0.58, pero los errores no cuestan igual. Con un criterio de costos queda en 0.36 | 05 |
| ¿Cuánto deja el modelo frente a contactar a todos? | 19,140 contra 12,525 en test (53% más) con mis supuestos de costos, contactando a poco más de la mitad | 05, 06 |
| ¿Y si solo puedo contactar a una parte? | En el 10% con mayor score, el 75% se iba, casi 3 veces más que en toda la base | 05, 07 |

## Lo que encontré

<table>
  <tr>
    <td><img src="imagenes/churn_antiguedad.png" width="400"></td>
    <td><img src="imagenes/churn_contrato_internet.png" width="400"></td>
  </tr>
  <tr>
    <td>Cancela el 52.9% de los clientes de 0 a 6 meses y el 9.5% de los que llevan más de 4 años.</td>
    <td>Mes a mes con fibra óptica cancela el 54.6%. Con contrato de dos años y DSL, el 1.9% (0.8% si no tienen internet).</td>
  </tr>
  <tr>
    <td><img src="imagenes/matriz_confusion.png" width="400"></td>
    <td><img src="imagenes/coeficientes_modelo.png" width="400"></td>
  </tr>
  <tr>
    <td>En test, el modelo detecta 337 de los 374 clientes que se van y contacta a 409 que no se iban.</td>
    <td>Variables que más empujan el churn hacia arriba o hacia abajo en la regresión logística.</td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="imagenes/curva_lift.png" width="800"></td>
  </tr>
  <tr>
    <td colspan="2" align="center">En test, el 10% de mayor score (141 clientes) incluye a 106 que se iban: 75%, casi 3 veces más que en toda la base.</td>
  </tr>
</table>

Los clientes que cancelan pagan más al mes, así que pesan el 30.5% del ingreso mensual aunque son el 26.5% de los clientes. El género no influye.

## Cómo lo hice

Siete notebooks que se leen en orden. En el 01 y el 02 entiendo los datos y cruzo cada variable contra el churn. En el 03 y el 04 limpio y preparo. En el 05 comparo regresión logística, SVM, Random Forest y XGBoost con validación cruzada repetida e intervalos de confianza. Ninguno superó a la regresión logística de forma demostrable, así que me quedé con ella porque sus coeficientes se pueden explicar a alguien de negocio. El umbral de decisión no es el 0.5 de siempre: lo elegí con un criterio de costos (0.36). En el 06 junto todo en conclusiones y en el 07 le pongo probabilidad de churn a cada cliente y dejo los datos listos para un dashboard.

## Lo que no pude resolver

Ojo con estas limitaciones, que también están explicadas en el notebook 06:

- Los costos son supuestos míos, no datos de la empresa. El umbral cambia bastante con ellos (de 0.10 a 0.87 según la combinación que probé).
- La precision es baja (0.45). Solo conviene contactar porque contactar es barato.
- La cifra del 76.9% está medida en la misma muestra donde definí el perfil, así que en clientes nuevos puede ser menor.
- Los cortes de antigüedad salieron del EDA con todo el dataset, lo que deja una fuga leve. Tampoco hice validación anidada.
- El dataset no trae motivo de cancelación ni fechas. El modelo dice quién tiene riesgo, no por qué se va, y no pude probarlo en el tiempo.
- Las probabilidades salen infladas por `class_weight="balanced"`: sirven para ordenar, no como probabilidad real.
- No revisé si el modelo rinde igual en todos los grupos, por ejemplo en adultos mayores.
- Una versión anterior del notebook 05 ya había mirado test. Los cambios posteriores los decidí con validación cruzada, pero las cifras de test no son del todo limpias.
- Los resultados son asociaciones. Ninguna acción de retención está probada.

## Qué sigue

Recalcular el umbral con los costos reales, armar el dashboard en Power BI con `data/clientes_con_score.csv` y probar una acción de retención con un grupo de control.

## Herramientas y cómo ejecutarlo

Python, pandas, NumPy, SciPy, statsmodels, scikit-learn, XGBoost, Matplotlib, Seaborn y Streamlit, en Jupyter.

```bash
git clone https://github.com/Jeru2003/telco-churn-prediction.git
cd telco-churn-prediction
pip install -r requirements.txt
jupyter notebook
```

Los notebooks están en `Notebooks/`, del 01 al 07.

El dataset original no está en el repositorio. Descárgalo de [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) y guárdalo como `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` antes de correr los notebooks 01 a 03.

## Demo interactiva

Una app en Streamlit para probar el modelo final. Tiene dos pestañas: evaluar un cliente (uno real del test o uno capturado a mano) y un simulador de campaña donde se mueven el costo de contactar, el valor de retener y la tasa de éxito para ver cómo cambia el mejor umbral.

```bash
streamlit run app.py
```

Usa `models/modelo_final.pkl`, `models/umbral_final.pkl` y `data/X_test.csv` / `data/y_test.csv`. El modelo se entrenó con scikit-learn 1.5.1, pandas 2.2.2 y numpy 1.26.4 (ver `models/versiones.txt`), así que conviene instalar con `requirements.txt`.

Jerusalen Estrada Ruiz · [LinkedIn](https://www.linkedin.com/in/data-estrada/)
