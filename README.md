# Clasificación de residuos mediante deep learning

Este proyecto forma parte del portafolio de implementación de deep learning. Su objetivo es desarrollar y evaluar modelos con Keras y TensorFlow para clasificar imágenes en seis categorías: botellas de plástico, envases de cartón para bebidas, envases metálicos, basura doméstica, papel y cartón, y vidrio.

## Datos y preparación

Utilicé el dataset [Garbage classification de Kaggle](https://www.kaggle.com/datasets/manonstr/tipe-webscraping). Revisé la lectura de las imágenes, eliminé copias exactas de la selección y excluí los grupos con etiquetas contradictorias. Después de la limpieza quedaron **7,041 imágenes**.

Para corregir la división de la primera entrega, junté las carpetas originales y realicé una nueva separación. También agrupé imágenes visualmente similares mediante un hash perceptual para mantenerlas en el mismo conjunto y reducir la posible fuga de información.

La distribución final fue:

| Conjunto | Imágenes | Porcentaje |
|---|---:|---:|
| Entrenamiento | 4,910 | 69.7 % |
| Validación | 973 | 13.8 % |
| Prueba | 1,158 | 16.4 % |

Se buscó una división aproximada de 80 % para desarrollo y 20 % para prueba, separando después la validación dentro del desarrollo. Las proporciones finales variaron por mantener unidos los grupos de imágenes similares.

Las imágenes se convirtieron a RGB y se redimensionaron a **160 × 160 píxeles**. La normalización se incluyó dentro de cada modelo. El notebook contiene el código para descargar los datos.

## Modelos y ajustes

Comparé cuatro estrategias sobre la misma partición:

- **A. CNN base:** tres bloques convolucionales, GlobalAveragePooling y capas densas.
- **B. CNN con aumento y regularización:** transformaciones aleatorias, BatchNormalization, Dropout y regularización L2, además de cambios en el número de filtros.
- **C. Transfer learning:** MobileNetV2 preentrenada en ImageNet, con la base congelada y una nueva cabeza de clasificación.
- **D. Fine-tuning:** ajuste de las últimas capas de MobileNetV2 con una tasa de aprendizaje menor.

Todos utilizaron EarlyStopping para recuperar los pesos con menor pérdida de validación.

| Modelo | Exactitud de validación |
|---|---:|
| CNN base | 68.86 % |
| CNN con aumento y regularización | 55.40 % |
| MobileNetV2 congelada | 95.48 % |
| MobileNetV2 con fine-tuning | **96.51 %** |

El transfer learning produjo la mayor mejora. El fine-tuning añadió 1.03 puntos porcentuales sobre MobileNetV2 congelada. La combinación de aumento y regularización no mejoró la CNN pequeña; como se modificaron varios componentes, no es posible atribuir ese resultado a una sola técnica.

## Resultados

Seleccioné MobileNetV2 con fine-tuning por su menor pérdida de validación. Después evalué el modelo en prueba, sin utilizar esos resultados para realizar ajustes posteriores.

| Métrica de prueba | Resultado |
|---|---:|
| Exactitud | **96.55 %** |
| F1 macro | **0.967** |
| Pérdida | **0.1151** |
| Errores | **40 de 1,158 imágenes** |

Como referencia, la CNN base obtuvo **72.11 % de exactitud** en la misma prueba. También comprobé que el modelo guardado reprodujera el resultado al cargarlo nuevamente.

## Limitaciones

El agrupamiento perceptual reduce las similitudes entre conjuntos, pero no garantiza identificar todas las fotografías del mismo objeto. Además, los resultados corresponden a una sola semilla y partición.

La cercanía entre validación y prueba no garantiza el mismo desempeño con imágenes externas. Sería necesario evaluar fotografías más variadas de residuos sucios, aplastados o con fondos complejos.

Como trabajo futuro, considero repetir los experimentos con distintas semillas, revisar etiquetas dudosas y evaluar el modelo con imágenes externas.

## Archivos del repositorio

- Notebook final `.ipynb`: preparación de datos, modelos, análisis y resultados ejecutados.
- `modelo_final.keras`: arquitectura y pesos de MobileNetV2 con fine-tuning.
- `clases.json`: orden de las categorías del modelo final.
- `README.md`: descripción del proyecto.

## Uso del modelo

El notebook puede revisarse en Google Colab o Jupyter. Para predecir sin repetir el entrenamiento, se carga `modelo_final.keras`, se recuperan las categorías de `clases.json` y se utiliza la función `predecir_imagen(ruta)` de la sección Aplicación.

La función recibe la ruta de una imagen y devuelve la categoría predicha, su puntuación softmax y las tres categorías con mayor puntuación. El preprocesamiento debe mantenerse igual al del entrenamiento; el modelo ya incluye la normalización.

La puntuación softmax no garantiza que la clasificación sea correcta.
