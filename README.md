![Proyecto de predicción de Customer Churn](imagenes/chrn1.png)

# Predicción de Customer Churn

**[Ver los reportes completos](https://jeru2003.github.io/telco-churn-prediction/)**

## Contexto de negocio

En una empresa de suscripción, retener a un cliente suele costar menos que conseguir uno nuevo, pero el equipo de retención tiene capacidad y presupuesto limitados: no puede contactar a toda la base. Por eso no basta con predecir quién cancelará; hay que decidir a quién contactar y cuánto se gana al hacerlo.

Con el dataset IBM Telco Customer Churn (7,043 clientes) respondí dos preguntas: **¿quién se va a cancelar y a quién conviene contactar primero?** El modelo estima el riesgo de cada cliente y el umbral de decisión se eligió con un criterio de costos, no solo de precisión.

## Lo que encontré

Cancela el 26.5% de los clientes. Se van sobre todo los nuevos y los de contrato mes a mes con fibra óptica.

El modelo detecta a 9 de cada 10 clientes que se van, pero de los que marca solo 45 de cada 100 se iba. Con costos supuestos, contactar según el modelo deja 53% más de utilidad que contactar a todos.

| Recall en test | ROC-AUC en test | Utilidad vs. contactar a todos (costos supuestos) | Churn en el 10% de mayor riesgo |
|:---:|:---:|:---:|:---:|
| 0.90 | 0.846 | 19,140 contra 12,525 | 75% |

<table>
  <tr>
    <td><img src="imagenes/churn_antiguedad.png" width="400"></td>
    <td><img src="imagenes/churn_contrato_internet.png" width="400"></td>
  </tr>
  <tr>
    <td>Cancela el 52.9% de los clientes de 0 a 6 meses y el 9.5% de los de más de 4 años.</td>
    <td>Mes a mes con fibra óptica cancela el 54.6%. Con dos años y DSL, el 1.9%.</td>
  </tr>
  <tr>
    <td><img src="imagenes/matriz_confusion.png" width="400"></td>
    <td><img src="imagenes/coeficientes_modelo.png" width="400"></td>
  </tr>
  <tr>
    <td>En test detecta 337 de 374 clientes que se van y contacta a 409 que no se iban.</td>
    <td>Variables que más empujan el churn en la regresión logística.</td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="imagenes/curva_lift.png" width="800"></td>
  </tr>
  <tr>
    <td colspan="2" align="center">En el 10% de mayor score (141 clientes), 106 se iban: 75%, casi 3 veces más que en toda la base.</td>
  </tr>
</table>

Los que cancelan pesan el 30.5% del ingreso mensual siendo el 26.5% de los clientes. El género no influye.

## Preguntas que respondí

| Pregunta | Respuesta | Notebook |
|---|---|---|
| ¿El tipo de contrato influye en el churn? | Sí. Cancela el 42.7% con mes a mes, el 11.3% con un año y el 2.8% con dos años | 01, 02 |
| ¿Qué pasa según el tipo de internet? | Fibra óptica cancela el 41.9% y DSL el 19.0%. Sin internet, el 7.4% | 01, 02 |
| ¿Cuándo se van los clientes? | Al inicio: cancela el 52.9% de los de 0 a 6 meses y el 9.5% de los de más de 4 años | 01, 02 |
| ¿Los servicios adicionales ayudan a retener? | Parece que sí. Sin seguridad en línea o soporte técnico cancela cerca del 42%; con ellos, cerca del 15% | 02 |
| ¿Cómo es el cliente con mayor riesgo? | Mes a mes, fibra óptica, sin seguridad en línea, sin soporte técnico y 6 meses o menos: 532 clientes y cancela el 76.9% | 02 |
| ¿Algún modelo supera a la regresión logística? | No de forma demostrable. Me quedé con ella porque puedo explicarla | 05 |
| ¿Qué umbral uso en vez de 0.5? | El F1 máximo está en 0.58, pero con criterio de costos queda en 0.36 | 05 |
| ¿Cuánto deja el modelo frente a contactar a todos? | 19,140 contra 12,525 en test (53% más), con costos supuestos | 05, 06 |
| ¿Y si solo puedo contactar a una parte? | En el 10% de mayor score, el 75% se iba | 05, 07 |

## Lo que no resolví

- **Los costos son supuestos míos.** De ahí sale el umbral, que va de 0.10 a 0.87 según la combinación.
- **La precisión es baja (0.45).** Solo conviene contactar porque es barato.
- **No hay fechas ni motivo de baja.** Sé quién tiene riesgo, no por qué se va, y no pude probarlo en el tiempo.
- **Las probabilidades no son reales.** `class_weight="balanced"` las infla: sirven para ordenar.
- **Las cifras de test no son del todo limpias.** Una versión anterior del notebook 05 ya había mirado test.

Hay otras limitaciones menores en el notebook 06. Todo son asociaciones: ninguna acción de retención está probada.

## Qué sigue

Recalcular el umbral con costos reales, armar el dashboard en Power BI con `data/clientes_con_score.csv` y probar una acción de retención con grupo de control.

## Notebooks

Siete en `Notebooks/`, para leer en orden: 01 entendimiento del negocio, 02 exploración, 03-04 limpieza y preparación, 05 modelado, 06 conclusiones, 07 scoring para dashboard.

## Cómo ejecutarlo

Python, pandas, scikit-learn, XGBoost, statsmodels, Matplotlib, Seaborn y Streamlit, en Jupyter.

```bash
git clone https://github.com/Jeru2003/telco-churn-prediction.git
cd telco-churn-prediction
pip install -r requirements.txt
jupyter notebook
```

El dataset no está en el repositorio. Descárgalo de [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) y guárdalo como `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` antes de correr los notebooks 01 a 03.

## Demo interactiva

App en Streamlit con dos pestañas: evaluar un cliente y un simulador de campaña, donde mueves costo, valor de retener y tasa de éxito para ver cómo cambia el mejor umbral.

```bash
streamlit run app.py
```

El modelo se entrenó con scikit-learn 1.5.1, pandas 2.2.2 y numpy 1.26.4 (ver `models/versiones.txt`), así que instala con `requirements.txt`.

Jerusalen Estrada Ruiz · [LinkedIn](https://www.linkedin.com/in/data-estrada/)
