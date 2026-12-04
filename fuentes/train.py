import os
import json
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay
)
from scipy.stats import ttest_rel

warnings.filterwarnings("ignore")
SEMILLA = 42

def obtener_metricas(y_true, y_pred, y_prob):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4)
    }

def guardar_modelo_mlflow(modelo, X_ejemplo):
    """Registra el modelo en MLflow autorizando árboles de sklearn en skops o usando cloudpickle."""
    tipos_confiables = ["sklearn.tree._tree.Tree"]
    try:
        mlflow.sklearn.log_model(
            sk_model=modelo,
            name="modelo_credito",
            input_example=X_ejemplo,
            skops_trusted_types=tipos_confiables
        )
    except Exception:
        mlflow.sklearn.log_model(
            sk_model=modelo,
            name="modelo_credito",
            input_example=X_ejemplo,
            serialization_format="cloudpickle"
        )

def main():
    os.makedirs("evidencias", exist_ok=True)
    df = pd.read_csv("datos/datos_limp/cartera_credito_clean.csv")
    X = df.drop(columns=["default"])
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEMILLA
    )

    cv_5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

    configuracion = {
        "Regresion_Logistica_Scorecard": {
            "modelo": LogisticRegression(max_iter=1000, random_state=SEMILLA),
            "parametros": {
                "C": [0.01, 0.1, 1.0, 10.0],
                "solver": ["liblinear", "lbfgs"],
                "class_weight": [None, "balanced"]
            }
        },
        "Random_Forest_Comite": {
            "modelo": RandomForestClassifier(random_state=SEMILLA),
            "parametros": {
                "n_estimators": [100, 200],
                "max_depth": [5, 8, 12, None],
                "min_samples_split": [2, 5, 10],
                "class_weight": [None, "balanced"]
            }
        }
    }

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Actividad5_Riesgo_Credito_Empresas")

    resultados = []
    puntajes_cv10 = {}
    modelos_finales = {}

    for nombre, cfg in configuracion.items():
        with mlflow.start_run(run_name=nombre):
            busqueda = GridSearchCV(
                estimator=cfg["modelo"],
                param_grid=cfg["parametros"],
                cv=cv_5,
                scoring="roc_auc",
                n_jobs=-1
            )
            busqueda.fit(X_train, y_train)
            mejor = busqueda.best_estimator_
            modelos_finales[nombre] = mejor

            y_pred = mejor.predict(X_test)
            y_prob = mejor.predict_proba(X_test)[:, 1]
            metricas = obtener_metricas(y_test, y_pred, y_prob)

            cv_10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEMILLA)
            scores_folds = cross_val_score(mejor, X_train, y_train, cv=cv_10, scoring="roc_auc")
            puntajes_cv10[nombre] = scores_folds
            metricas["cv_roc_auc_mean"] = round(float(np.mean(scores_folds)), 4)
            metricas["cv_roc_auc_std"] = round(float(np.std(scores_folds)), 4)

            mlflow.log_param("algoritmo", nombre)
            mlflow.log_param("semilla", SEMILLA)
            mlflow.log_param("validacion_cruzada", "5-Fold_Stratified")
            mlflow.log_params(busqueda.best_params_)
            mlflow.log_metrics(metricas)

            fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
            sns.heatmap(
                confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="YlGnBu",
                xticklabels=["Vigente (0)", "Default (1)"],
                yticklabels=["Vigente (0)", "Default (1)"], ax=ax_cm
            )
            ax_cm.set_title(f"Matriz de Confusión - {nombre}")
            ax_cm.set_xlabel("Predicción del Modelo")
            ax_cm.set_ylabel("Estatus Real de Cartera")
            ruta_cm = f"evidencias/cm_{nombre}.png"
            plt.tight_layout()
            plt.savefig(ruta_cm, dpi=140)
            plt.close(fig_cm)
            mlflow.log_artifact(ruta_cm)

            guardar_modelo_mlflow(mejor, X_train.iloc[:5])

            resultados.append({
                "Modelo": nombre,
                "Mejores_Parametros": str(busqueda.best_params_),
                **metricas
            })

    t_stat, p_val = ttest_rel(
        puntajes_cv10["Random_Forest_Comite"],
        puntajes_cv10["Regresion_Logistica_Scorecard"]
    )
    analisis_est = {
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
        "diferencia_significativa_5_porciento": bool(p_val < 0.05)
    }
    with open("evidencias/comparacion_estadistica.json", "w") as f:
        json.dump(analisis_est, f, indent=2)

    df_res = pd.DataFrame(resultados)
    df_res.to_csv("evidencias/tabla_comparativa_banca.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    df_largo = df_res.melt(
        id_vars="Modelo",
        value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"],
        var_name="Métrica", value_name="Valor"
    )
    sns.barplot(data=df_largo, x="Métrica", y="Valor", hue="Modelo", ax=axes[0], palette="Paired")
    axes[0].set_ylim(0.4, 0.95)
    axes[0].set_title("Desempeño Comparativo en Conjunto de Prueba")

    for nombre, mod in modelos_finales.items():
        RocCurveDisplay.from_estimator(mod, X_test, y_test, ax=axes[1], name=nombre)
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1].set_title("Curvas ROC (Poder Discriminante de Riesgo)")

    plt.tight_layout()
    plt.savefig("evidencias/comparacion_modelos_banca.png", dpi=150)
    plt.close(fig)

    print("\n=== TABLA COMPARATIVA DE MODELOS DE RIESGO ===")
    print(df_res.to_string(index=False))
    print("\n=== PRUEBA ESTADÍSTICA PAREADA (t-test sobre 10-Fold CV ROC-AUC) ===")
    print(analisis_est)

if __name__ == "__main__":
    main()
