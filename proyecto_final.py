import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import plotly.express as px

# -------------------------------------------------------------
# TÍTULO
# -------------------------------------------------------------
st.title("🌸 Clasificación de Flores Iris - Proyecto Final Minería de Datos")

# -------------------------------------------------------------
# CARGAR DATASET
# -------------------------------------------------------------
data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["species"] = data.target

st.subheader("📊 Dataset Original")
st.write(df.head())

# -------------------------------------------------------------
# DIVIDIR DATOS
# -------------------------------------------------------------
X = df.iloc[:, :4]
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------------------------------------
# NORMALIZACIÓN
# -------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------------------
# MODELO KNN
# -------------------------------------------------------------
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_scaled, y_train)

# Predicciones
y_pred = model.predict(X_test_scaled)

# -------------------------------------------------------------
# MÉTRICAS
# -------------------------------------------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

st.subheader("📈 Métricas del Modelo")
st.write(f"**Accuracy:** {accuracy:.4f}")
st.write(f"**Precision:** {precision:.4f}")
st.write(f"**Recall:** {recall:.4f}")
st.write(f"**F1 Score:** {f1:.4f}")

# -------------------------------------------------------------
# PREDICCIÓN DEL USUARIO
# -------------------------------------------------------------
st.subheader("🔮 Predicción de Nueva Flor")

sl = st.number_input("Sepal Length (cm):", min_value=0.0)
sw = st.number_input("Sepal Width (cm):", min_value=0.0)
pl = st.number_input("Petal Length (cm):", min_value=0.0)
pw = st.number_input("Petal Width (cm):", min_value=0.0)

if st.button("Predecir"):
    nuevo = [[sl, sw, pl, pw]]
    nuevo_scaled = scaler.transform(nuevo)
    pred = model.predict(nuevo_scaled)[0]
    especie = data.target_names[pred]

    st.success(f"🌼 La flor pertenece a la especie: **{especie.upper()}**")

    # -------- Gráfico 3D --------
    df_plot = df.copy()
    df_plot["species_name"] = df_plot["species"].apply(lambda x: data.target_names[x])

    fig = px.scatter_3d(
        df_plot,
        x="sepal length (cm)",
        y="petal length (cm)",
        z="petal width (cm)",
        color="species_name",
        title="Posición de la flor dentro del dataset (3D)"
    )

    fig.add_scatter3d(
        x=[sl], y=[pl], z=[pw],
        mode="markers",
        marker=dict(size=6, color="black"),
        name="Nueva flor"
    )

    st.plotly_chart(fig)

# -------------------------------------------------------------
# VISUALIZACIONES EXTRA
# -------------------------------------------------------------
st.subheader("📉 Histogramas de las Variables")
st.bar_chart(df.iloc[:, :4])

