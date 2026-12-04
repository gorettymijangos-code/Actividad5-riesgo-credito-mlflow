import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preparar_cartera_credito(ruta_entrada: str, ruta_salida: str) -> pd.DataFrame:
    """Limpia expedientes, aplica reglas crediticias, codifica y estandariza variables."""
    df = pd.read_csv(ruta_entrada)
    filas_origen = len(df)

    # 1. Eliminar duplicados y descartar atributos personales ajenos al crédito empresarial
    df = df.drop_duplicates()
    excluir = ["own_telephone", "personal_status", "foreign_worker"]
    df = df.drop(columns=[c for c in excluir if c in df.columns])

    # 2. Manejo de faltantes implícitos en comprobación de liquidez y garantías
    df["savings_status"] = df["savings_status"].replace("no known savings", np.nan)
    df["property_magnitude"] = df["property_magnitude"].replace("no known property", np.nan)

    # Indicador de alerta por documentación incompleta en el expediente
    df["expediente_incompleto"] = (
        df["savings_status"].isna() | df["property_magnitude"].isna()
    ).astype(int)

    # Imputación condicionada por perfil de historial y patrimonio
    moda_ahorro = df["savings_status"].mode()[0]
    df["savings_status"] = df.groupby("credit_history")["savings_status"].transform(
        lambda x: x.fillna(x.mode()[0] if not x.mode().empty else moda_ahorro)
    )

    moda_garantia = df["property_magnitude"].mode()[0]
    df["property_magnitude"] = df.groupby("housing")["property_magnitude"].transform(
        lambda x: x.fillna(x.mode()[0] if not x.mode().empty else moda_garantia)
    )

    # 3. Reglas de negocio financieras y acotamiento de montos extremos (percentil 99)
    df = df[(df["credit_amount"] > 0) & (df["duration"] > 0) & (df["age"] >= 18)]
    techo_monto = df["credit_amount"].quantile(0.99)
    df["credit_amount"] = np.clip(df["credit_amount"], 0, techo_monto)

    # Indicador de exigencia mensual estimada
    df["carga_mensual_est"] = df["credit_amount"] / df["duration"]

    # 4. Variable objetivo binaria: 1 = Incumplimiento (Default), 0 = Cartera Vigente
    df["default"] = (df["class"].astype(str).str.lower() == "bad").astype(int)
    df = df.drop(columns=["class"])

    # 5. Codificación de variables categóricas
    categoricas = df.select_dtypes(include=["object", "category"]).columns.tolist()
    df = pd.get_dummies(df, columns=categoricas, drop_first=True, dtype=int)

    # 6. Estandarización de variables cuantitativas
    numericas = [
        "duration", "credit_amount", "installment_commitment",
        "residence_since", "age", "existing_credits",
        "num_dependents", "carga_mensual_est"
    ]
    scaler = StandardScaler()
    df[numericas] = scaler.fit_transform(df[numericas])

    df.to_csv(ruta_salida, index=False)
    print(f"Base limpia generada ({filas_origen} -> {len(df)} registros) en: {ruta_salida}")
    return df

if __name__ == "__main__":
    preparar_cartera_credito(
        "datos/datos_ini/cartera_credito_raw.csv",
        "datos/datos_limp/cartera_credito_clean.csv"
    )
