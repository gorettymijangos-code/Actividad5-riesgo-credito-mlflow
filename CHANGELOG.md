# CHANGELOG - Bitacora de Versionamiento y Resultados

## [v1.2.0] - Entrenamiento, Ajuste y Auditoria en MLflow
- Ejecucion de fuentes/train.py con GridSearchCV (5 pliegues estratificados, metrica roc_auc, semilla 42).
- Registro en MLflow (Actividad5_Riesgo_Credito_Empresas) de hiperparametros optimos, metricas (accuracy, precision, recall, f1_score, roc_auc), matrices de confusion y modelos.
- Comparacion estadistica mediante prueba t de Student pareada en validacion cruzada de 10 pliegues.

## [v1.1.0] - Preparacion y Estandarizacion de Cartera (datos/datos_limp/cartera_credito_clean.csv)
- Eliminacion de duplicados y variables personales ajenas al dictamen crediticio empresarial.
- Tratamiento de valores nulos implicitos en ahorros y garantias, creacion de expediente_incompleto y carga_mensual_est.
- Control de valores extremos (p99) en monto de credito, codificacion One-Hot y escalado con StandardScaler.

## [v1.0.0] - Resguardo de Cartera Original (datos/datos_ini/cartera_credito_raw.csv)
- Descarga de los 1,000 expedientes publicos desde OpenML (credit-g) y registro de hash SHA-256 inicial.
