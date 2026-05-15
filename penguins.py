import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler

# cargar y limpiar dataset
df = sns.load_dataset("penguins").dropna()

# preprocesamiento
le = LabelEncoder()
df["species_enc"] = le.fit_transform(df["species"])
df["sex_enc"] = le.fit_transform(df["sex"])
df["island_enc"] = le.fit_transform(df["island"])

# seleccionar atributos
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
X = df[features]
y = df["species_enc"]

# dividir en 20% test y 80% train
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# modelos de clasificación (naive bayes y árbol de decisión)
# naive bayes
model_nb = GaussianNB().fit(X_train, y_train)
print("Especies:", le.classes_)
print(f"Probabilidades a Priori: {model_nb.class_prior_}")
print(f"Medias aprendidas (theta): {model_nb.theta_}")
print(f"Varianzas aprendidas (sigma): {model_nb.var_}")

# arbol de decisión
model_dt = DecisionTreeClassifier(max_depth=3).fit(X_train, y_train)
plt.figure(figsize=(20, 10))
plot_tree(
    model_dt,
    feature_names=features,
    class_names=le.classes_,
    filled=True,
    rounded=True,
    fontsize=12,
)
plt.title("Estructura del árbol de decisión")
plt.savefig("arbol_decision.png")

# modelo de clustering (k-means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=3, random_state=42).fit(X_scaled)
df["cluster"] = kmeans.labels_

# gráficas
plt.style.use("ggplot")

# scatter de picos
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x="bill_length_mm", y="bill_depth_mm", hue="species")
plt.title("Análisis de pico por especie")
plt.savefig("picos.png")

# boxplot de peso
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x="species", y="body_mass_g")
plt.title("Distribución de peso por especie")
plt.savefig("peso.png")

# densidad de aleta
plt.figure(figsize=(10, 6))
sns.kdeplot(
    data=df,
    x="flipper_length_mm",
    hue="species",
    fill=True,
    common_norm=False,
    palette="viridis",
    alpha=0.5,
)
plt.title("Distribución de Densidad: Longitud de la Aleta por Especie")
plt.xlabel("Longitud de la Aleta (mm)")
plt.savefig("densidad_aleta.png", bbox_inches="tight")

# matriz de confusión naive bayes
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, model_nb.predict(X_test))
sns.heatmap(
    cm, annot=True, xticklabels=le.classes_, yticklabels=le.classes_, cmap="Blues"
)
plt.title("Matriz de confusión de naive bayes")
plt.savefig("confusion_nb.png")

# matriz de confusión árbol de decisión
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, model_dt.predict(X_test))
sns.heatmap(
    cm, annot=True, xticklabels=le.classes_, yticklabels=le.classes_, cmap="Blues"
)
plt.title("Matriz de confusión del árbol de decisión")
plt.savefig("confusion_dt.png")

# comparación clusters
plt.figure(figsize=(12, 7))
sns.scatterplot(
    data=df,
    x="bill_length_mm",
    y="bill_depth_mm",
    hue="cluster",
    style="species",
    palette="viridis",
    s=100,
)
plt.subplots_adjust(right=0.8)
plt.title("Análisis de pico por especie (clusters K-means)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.savefig("comparacion_clusters.png")

# accuracies
print(f"Accuracy de Naive Bayes: {accuracy_score(y_test, model_nb.predict(X_test))}")
print(
    f"Accuracy de Árbol de decisión: {accuracy_score(y_test, model_dt.predict(X_test))}"
)

# imprimir información sobre clusters kmeans
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)
centroides_escalados = kmeans.cluster_centers_
centroides_reales = scaler.inverse_transform(centroides_escalados)
df_centroides = pd.DataFrame(
    centroides_reales, columns=features, index=[f"Cluster {i}" for i in range(3)]
)

print("--- Coordenadas de los Centroides (Valores Reales) ---")
print(df_centroides)

# imprimir tabla comparativa con resultados de kmeans
tabla_comparativa = pd.crosstab(
    df["species"],
    df["cluster"],
    rownames=["Especie Real"],
    colnames=["Cluster Predicho"],
)

print("--- Tabla de Contingencia ---")
print(tabla_comparativa)
