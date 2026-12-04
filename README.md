# Actividad 5: Modelos de Riesgo de Credito Empresarial y Trazabilidad con MLflow

Proyecto aplicado de clasificacion crediticia orientado a Banca de Empresas y PyMEs, integrando limpieza reproducible, versionamiento de datos, ajuste de hiperparametros mediante validacion cruzada y registro de experimentos con MLflow.

## Estructura del Repositorio
- datos/datos_ini/: Base original OpenML credit-g sin modificaciones (v1.0)
- datos/datos_limp/: Cartera depurada, codificada y estandarizada (v1.1)
- fuentes/entrena.ipynb: Cuaderno principal ejecutado en Google Colab
- fuentes/datos_prep.py: Reglas de negocio crediticias, imputacion y escalado
- fuentes/train.py: Calibracion con GridSearchCV y registro en MLflow
- evidencias/: Visualizaciones exploratorias, matrices de confusion y curvas ROC
- README.md: Guia de reproduccion y criterios adoptados
- CHANGELOG.md: Historial de versiones del dataset y modelos

## Instrucciones de Reproduccion
1. Instalar librerias necesarias: pip install mlflow scikit-learn pandas numpy matplotlib seaborn scipy
2. Preparar la base limpia: python fuentes/datos_prep.py
3. Ejecutar entrenamiento y registro en MLflow: python fuentes/train.py
4. Consultar el panel de MLflow: mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

## Decisiones Tecnicas y de Negocio
- Manejo de opacidad documental: identificacion de expedientes sin comprobacion de liquidez o garantias, creacion de la bandera expediente_incompleto e imputacion condicionada.
- Variables financieras: calculo de carga_mensual_est (credit_amount / duration) y acotamiento al percentil 99 en montos solicitados.
- Evaluacion comparativa: contraste entre Regresion Logistica y Random Forest con validacion cruzada estratificada y prueba t pareada.
