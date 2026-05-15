import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.title("Dashboard de Pingüinos de Palmer 🐧")

df = sns.load_dataset("penguins").dropna()

# filtros laterales
especie = st.sidebar.multiselect(
    "Selecciona Especies", df["species"].unique(), default=df["species"].unique()
)
data_filtrada = df[df["species"].isin(especie)]

# visualización interactiva
st.write("### Distribución de Características")
eje_x = st.selectbox(
    "Eje X", ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
)
eje_y = st.selectbox(
    "Eje Y", ["body_mass_g", "flipper_length_mm", "bill_depth_mm", "bill_length_mm"]
)

fig, ax = plt.subplots()
sns.scatterplot(data=data_filtrada, x=eje_x, y=eje_y, hue="species", ax=ax)
st.pyplot(fig)

st.write("### Estadísticas Descriptivas")
st.dataframe(data_filtrada.describe())
