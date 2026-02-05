import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import warnings
import os

warnings.filterwarnings("ignore")
sns.set(style="whitegrid")

output_folder = "RESULT"
os.makedirs(output_folder, exist_ok=True)

# =====================================================
# 1. DATA LOADING
# =====================================================
def load_datasets():
    india_crop = pd.read_csv("India Agriculture Crop Production.csv")
    pesticides = pd.read_csv("pesticides.csv")
    return india_crop, pesticides

# =====================================================
# 2. DATA CLEANING
# =====================================================
def clean_pipeline(df):
    df.columns = df.columns.str.strip().str.replace(" ", "_")

    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()

    df["Year"] = df["Year"].astype(str).str.extract(r"(\d{4})")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Area"] = pd.to_numeric(df["Area"], errors="coerce")
    df["Production"] = pd.to_numeric(df["Production"], errors="coerce")

    df.dropna(subset=["Year", "Area", "Production"], inplace=True)
    df = df[(df["Production"] > 0) & (df["Area"] > 0)]

    df["Yield"] = df["Production"] / df["Area"]

    return df

# =====================================================
# 3. MACHINE LEARNING
# =====================================================
def run_ml_analysis(df):
    df = df.sample(50000, random_state=42) if len(df) > 50000 else df.copy()

    encoders = {}
    for col in ["State", "District", "Crop", "Season"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df[["State", "District", "Crop", "Season", "Area", "Year"]]
    y = df["Production"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train[["Area", "Year"]] = scaler.fit_transform(X_train[["Area", "Year"]])
    X_test[["Area", "Year"]] = scaler.transform(X_test[["Area", "Year"]])

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=15, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
        )
    }

    results = []
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        predictions[name] = preds
        results.append({"Model": name, "R2": r2_score(y_test, preds)})

    return df, y_test, predictions, models["Random Forest"], X.columns, results

# =====================================================
# 4. VISUALIZATION (GRAPHS 1–7)
# =====================================================
def generate_graphs(df, pesticides_df, y_test, preds, rf_model, feature_names, results):

    # ---------------- GRAPH 1 ----------------
    plt.figure(figsize=(10, 6))
    top_crops = df.groupby("Crop")["Production"].sum().sort_values(ascending=False).head(10)
    sns.barplot(x=top_crops.values, y=top_crops.index, palette="viridis")
    plt.title("1. Top 10 Most Produced Crops")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "top_crops.png"))
    plt.close()

    # ---------------- GRAPH 2 ----------------
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=df, x="Year", y="Production", estimator="sum")
    plt.title("2. Historical Crop Production Trend Since 1997")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "production_trend.png"))
    plt.close()

    # ---------------- GRAPH 3 ----------------
    india_pest = pesticides_df[pesticides_df["Area"] == "India"]
    if not india_pest.empty:
        plt.figure(figsize=(10, 5))
        sns.lineplot(data=india_pest, x="Year", y="Value", marker="o", color="red")
        plt.title("3. Pesticide Usage Trend in India")
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, "pesticide_usage.png"))
        plt.close()

    # ---------------- GRAPH 4 ----------------
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.select_dtypes(np.number).corr(),
                annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("4. Correlation Matrix of Numeric Features")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "correlation_matrix.png"))
    plt.close()

    # ---------------- GRAPH 5 ----------------
    plt.figure(figsize=(8, 6))
    sns.barplot(x="Model", y="R2", data=pd.DataFrame(results), palette="magma")
    plt.title("5. Model Performance Comparison (R² Score)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "model_performance.png"))
    plt.close()

    # ---------------- GRAPH 6 ----------------
    plt.figure(figsize=(10, 6))
    pd.Series(rf_model.feature_importances_, index=feature_names)\
        .sort_values().plot(kind="barh", color="green")
    plt.title("6. Random Forest Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "rf_feature_importance.png"))
    plt.close()

    # ---------------- GRAPH 7 ----------------
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, preds["Random Forest"], alpha=0.3)
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], "r--")
    plt.xscale("log")
    plt.yscale("log")
    plt.title("7. Actual vs Predicted Production")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "actual_vs_predicted.png"))
    plt.close()

# =====================================================
# MAIN
# =====================================================
raw_df, pest_df = load_datasets()
df_clean = clean_pipeline(raw_df)
df_ml, y_test, predictions, rf_model, features, results = run_ml_analysis(df_clean)
generate_graphs(df_ml, pest_df, y_test, predictions, rf_model, features, results)

print("\n--- SUCCESS: Graphs 1 to 7 generated in RESULT folder ---")
