# Proyecto 2: "Clasificación de Sentimientos en Reseñas de Producto"

## Descripción del problema

El objetivo de este proyecto es construir un sistema de clasificación binaria de sentimientos (positivo / negativo) a partir de textos sobre reseñas de productos de Amazon. Actualmente las empresas de e-commerce necesitan procesar miles de reseñas diarias para poder analizar la percepción de sus productos, priorizar soporte al cliente y detectar caídas de calidad de forma temprana, sin depender de una revisión manual que resulta poco eficiente.

El problema es relevante dado que el lenguaje natural es ambiguo, por esa misma razón una reseña puede contener negaciones ("no es tan bueno como esperaba"), sarcasmo, comparaciones mixtas ("el sonido es excelente pero la batería es pésima") o vocabulario específico del dominio, un clasificador debe capturar estas relaciones semánticas y no solo la presencia de palabras "positivas" o "negativas" de forma aislada.

Dado el texto de una reseña, ¿es posible predecir si su polaridad es positiva o negativa con un nivel de desempeño competitivo, comparando un enfoque clásico de Machine Learning contra un modelo de Deep Learning preentrenado?

## Descripción del Dataset y Fuente.

La base de datos llamada Amazon Reviews Polarity, tiene un formato FastText, `__label__1` y `__label__2`, a través de la fuente de Kaggle llamado como *Amazon Reviews for Sentiment Analysis*, el cual cuenta con dos archivos fuente `train.ft.txt.bz2` y `test.ft.txt.bz2`,
el tamaño de la base de datos esta bajo restricción por capacidad computacional, el cual se trabajó con un subconjunto de **60.000** reseñas para entrenamiento/validación y **15.000** para test, tomadas de forma secuencial desde los archivos principales, donde tenemos 
etiquetas `0 = NEGATIVO`, `1 = POSITIVO` referentes al mapeo desde `__label__1`= 0 y `__label__2`= 1,
por otro lado, el dataset esta practimente equilibrado demostrando 50,55% positivas vs 49,45% negativas en el set de entrenameinto, en cual se aplico
una normalización de espacios en blanco, remoción de duplicados y verificación en el caso de existiera fuga de datos, donde aproximadamente se tiene un total de 439 caracteres y 80 palabras por reseña, por otro lado,
se debe contemplar que las reseñas negativas tienden a ser en promedio más largas (454 caracteres) que las positivas (424 caracteres), donde se refleja que los usuarios 
insatisfechos tienden a explicar de forma extensa su queja.

<img width="630" height="470" alt="image" src="https://github.com/user-attachments/assets/7ad460ec-4fc4-4d19-b7aa-d3af6ccc6f2a" />

<img width="799" height="393" alt="image" src="https://github.com/user-attachments/assets/f14b93bb-ab57-40fa-b66f-03db9b6203a0" />

<img width="618" height="393" alt="image" src="https://github.com/user-attachments/assets/2bd97373-3343-4d5e-aeb0-5f7348a4d04c" />

Del análisis de n-gramas por clase se observa que las reseñas negativas concentran términos como *not*, *if you*, *do not*, *did not*, *waste your* (money), mientras que las positivas concentran *great*, *good*, *very good*, *highly recommend*, *better than*. Esto confirma que la negación y los modificadores de intensidad son señales clave para distinguir polaridad, lo que motiva parte de las decisiones de preprocesamiento que van a reflejar mas adelante.

## Justificación del modelo seleccionado

Para el desarrollo de este proyecto se comparan dos enfoques  distintos, para evidenciar el salto que ofrece el aprendizaje de representaciones (Deep Learning) por sobre un modelo probabilístico clásico:

### 1. Modelo baseline, TF-IDF, Naive Bayes.

Las ventajas de este modelo es que es extremadamente rápido de entrenar, funciona muy bien con datos de **alta dimención** como texto vectorizado (bag of words / TF-IDF), y no requiere GPU. Es la elección natural como punto de comparación porque asume independencia condicional entre features dado el teorema de Bayes, lo cual se puede demostrar que es una simplificación fuerte pero que en la práctica rinde bien en clasificación de texto.
por otro lado, las limitaciones para este modelo al asumir independencia, no captura el orden ni el contexto en que aparecen los términos, más allá de los n-gramas explícitos que se le entreguen como feature, no se logran entiender las negaciones compuestas, sarcasmo, ni relaciones semánticas entre sinónimos.

### 2. Modelo Deep Learning preentrenado: DistilBERT.

Continuando con las ventajas del modelo Deep Learning preentrenado DistilBERT es un modelo Transformer preentrenado que ya "sabe" una representación del lenguaje,  del cual es obtenida sobre enormes corpus de texto, en vez de entrenar una arquitectura desde cero, se aprovecha **Transfer Learning** que solo se ajusta (*fine-tuning*) la cabeza de clasificación y se modifican sus pesos internos, lo que reduce considerablemente el costo de entrenamiento comparado con entrenar un Transformer completo desde cero, a diferencia de TF-IDF, sus representaciones capturan orden, contexto y dependencias de largo alcance en el texto (por ejemplo, negaciones y matices).

En cuanto a sus limitancias, este modelo tiene un mayor costo computacional y de memoria, por lo que requiere más cuidado para evitar overfitting cuando se entrena con pocos datos o pocas épocas, y por la naturaleza del modelo que tiende a dificultar la interpretación directa de por qué predice cada clase,
dado que el propio EDA mostró que la polaridad depende fuertemente de negaciones y matices ("not", "do not", "did not", "very good"), un modelo que entiende contexto secuencial es la elección más adecuada para maximizar desempeño, siempre que se controlen los riesgos de overfitting mencionados.

## Metodología

El desarrollo siguió un pipeline experimental estándar de NLP carga, limpieza, EDA, feature engineering, modelamiento, la evaluación a continuación se detalla y argumenta cada etapa.

### 1. Reproducibilidad

Se fijó una semilla global (`SEED = 42`) en `random`, `numpy`, `torch` y `transformers.set_seed`, junto con `torch.backends.cudnn.deterministic = True` y `cudnn.benchmark = False`, dado que si el split de datos, la inicialización de pesos o el orden de batches variara entre ejecuciones, cualquier diferencia de desempeño observada entre el baseline y DistilBERT podría deberse al azar y no a una diferencia real de capacidad de los modelos, al poder fijar la semilla convierte la comparación en un experimento controlado.

### 2. Carga de datos

Para la realización del proyecto se leyeron los archivos `train.ft.txt.bz2` y `test.ft.txt.bz2` (formato FastText) de forma **streaming**, deteniéndose al alcanzar 60.000 filas de entrenamiento y 15.000 de test. Se optó por este límite, en vez de cargar el dataset completo de aproximadamente de 3,6 millones de reseñas por una razón de limitancias en el equipo el cual se ejecutó el codigo, el fine-tuning de un Transformer sobre el corpus completo excede el tiempo y la memoria disponibles. El submuestreo se hizo de forma secuencial y no aleatoria, lo cual se compensa más adelante verificando que la proporción de clases se mantenga cercana al 50/50.

### 3. Limpieza y verificación de integridad

Se normalizaron espacios en blanco redundantes y se eliminaron registros duplicados, el paso más importante de esta etapa es la **verificación explícita de fuga de datos**, debido a lo anterior se calculó la intersección de textos entre `train` y `test`, confirmando que es igual a 0, lo que resulta fundamental porque, si una misma reseña apareciera en ambos conjuntos, las métricas de test estarían infladas artificialmente y no reflejarían la capacidad real de generalización del modelo.

Se caracterizó el dataset en tres dimensiones: (a) balance de clases, (b) estadísticas de longitud de texto (caracteres, palabras, uso de mayúsculas, signos de puntuación) y (c) contenido léxico mediante n-gramas TF-IDF por clase. El EDA para este proyecto demuestra que sus hallazgos determinan decisiones posteriores.

### 5. Feature engineering.

- **Baseline:** vectorización **TF-IDF** con n-gramas (1,2), minúsculas y normalización Unicode, se incluyen bigramas deliberadamente porque, como mostró el EDA, gran parte de la señal discriminante vive en pares de palabras ("if you", "do not", "very good") que un modelo de unigramas puro no podría capturar. TF-IDF, además, pondera hacia abajo palabras muy frecuentes en todo el corpus como artículos y preposiciones, destacando los términos realmente distintivos de cada clase.
- **DistilBERT:** se usa la tokenización nativa del modelo (`AutoTokenizer`, `max_length=256`) sin remover negaciones ni puntuación, lo que demuestra una asimetría respecto al baseline, sino una decisión de diseño, Transformer fue preentrenado para explotar ese tipo de señales (orden, negación, puntuación como marcador de énfasis o ironía). Por otro lado eliminarlas equivaldría a quitarle información al modelo que sí sabe aprovecharla, mientras que dejarlas en un modelo como Naive Bayes aportaría poco o generaría ruido.

### 6. División de datos

Se particionó en `train` (51.000) / `validation` (9.000) / `test` (15.000) usando `train_test_split` clasificado por clase, preservando la proporción aproximada de 50/50 en los tres subconjuntos. La clasificación es importante porque, aun cuando el dataset global está balanceado, un split aleatorio podría generar por azar una validación o un test con un desbalance leve que sesgue la comparación de métricas entre modelos.

### 7. Modelo baseline: Naive Bayes Multinomial

Se entrenó `MultinomialNB(alpha=0.5)` sobre la matriz TF-IDF completa de 51.000 ejemplos, el hiperparámetro `alpha` se fijó en 0.5 en lugar del valor por defecto (1.0) para reducir el suavizado y permitir que el modelo confíe algo más en las frecuencias observadas, dado que se dispone de un volumen de datos considerable (51.000 ejemplos) donde el riesgo de probabilidades cero por escasez de datos es bajo.

### 8. Selección y configuración del modelo preentrenado

Se eligió `distilbert-base-uncased`, DistilBERT retiene la mayor parte del desempeño de BERT en tareas de clasificación de texto con significativamente menos parámetros y mayor velocidad de inferencia, lo cual es determinante en un entorno con recursos de cómputo restringidos como el de este proyecto, se usó la variante *uncased* porque para realizar la clasificación de sentimiento en reseñas de producto, la distinción entre mayúsculas y minúsculas aporta señal comparada con el costo de un vocabulario más grande.

### 9. Entrenamiento y optimización

Por limitaciones de hardware, el fine-tuning se realizó sobre un subconjunto de 4.000 ejemplos de entrenamiento y 1.000 de validación, los hiperparámetros clave y su justificación:

- `learning_rate = 2e-5`: es el orden de magnitud estándar recomendado en la literatura de fine-tuning de Transformers, demostrando ser la tasas más altas que tienden a destruir el conocimiento preentrenado ("catastrophic forgetting"), mientras que tasas más bajas subutilizan el presupuesto de solo 2 épocas disponible.
- `batch_size = 2` con `gradient_accumulation_steps = 4` indica un batch efectivo de 8, la acumulación de gradientes permite simular un batch mayor que estabiliza la estimación del gradiente sin exceder la memoria.
- `num_train_epochs = 2` con `warmup_steps = 100` y *scheduler* lineal, el *warmup* evita que los primeros pasos de entrenamiento donde el gradiente es más ruidoso, desestabilicen los pesos preentrenados con una tasa de aprendizaje ya alta.

### 10. Control de overfitting.

Dado que se entrena un modelo de aproximadamente 67M de parámetros sobre solo 4.000 ejemplos, el riesgo de sobreajuste es alto, por lo que  se mitigó con cuatro mecanismos combinados,
'weight_decay = 0.01' , regularización que penaliza pesos grandes, favoreciendo soluciones más simples y generalizables,
'max_grad_norm = 1.0', evita que gradientes anormalmente grandes que suelen ser frecuentes en Transformers durante los primeros pasos, provoquen actualizaciones inestables que degraden las representaciones preentrenadas,
**Early stopping** monitoreando `f1_macro` en validación entiene el entrenamiento si el modelo deja de mejorar, evitando que continúe memorizando el set de entrenamiento reducido
`load_best_model_at_end = True`, garantiza que el final entregado sea el de mejor `f1_macro` en validación a lo largo de todas las épocas, y no el de la última iteración.

### 11. Evaluación

Se calcularon *accuracy*, *precision*, *recall*, *F1* y *ROC-AUC* en dos momentos distintos,
en primera instancia, durante el entrenamiento, sobre el subconjunto de validación, para decidir cuándo detener el entrenamiento y qué punto en específico conservar,
Al finalizar, sobre el set de validación completo con 9.000 ejemplos y unca usado para ajustar pesos, sobre el set de test con 15.000 ejemplos completamente aislados desde el split inicial, evaluar el test una sola vez y no usarlo iterativamente para ajustar hiperparámetros es la práctica correcta para que la métrica reportada sea una estimación honesta de generalización, no una optimizada indirectamente contra el propio test.

### 12. Visualización de resultados

Se generaron curvas de pérdida y de F1-macro por época para analizar el comportamiento del entrenamiento, matrices de confusión absoluta y normalizada para entender qué tipo de error comete cada modelo, y curvas ROC comparativas para evaluar el poder discriminativo de ambos modelos independientemente del umbral de decisión elegido.

### 13. Comparación final

Se consolidaron las métricas de ambos modelos, condición indispensable para que la comparación sea válida, donde ambos modelos fueron expuestos exactamente a los mismos 15.000 ejemplos.

## Resultados

### Modelo baseline: TF-IDF + Naive Bayes , n=15.000.

| Clase | Precisión | Recall | F1-score | Soporte |
|---|---|---|---|---|
| NEGATIVO | 0.88 | 0.90 | 0.89 | 7.483 |
| POSITIVO | 0.90 | 0.87 | 0.89 | 7.517 |

**Accuracy global:** 0.8877 , **F1-macro:** 0.8877 , **F1-weighted:** 0.8877

El hecho de que `f1_macro` y `f1_weighted` sean prácticamente idénticos (0.8877 en ambos casos) es en sí mismo un dato informativo, lo confirma que el test está efectivamente balanceado (7.483 vs. 7.517 ejemplos) y que, por lo tanto, el modelo no está obteniendo un buen `accuracy` a costa de una clase minoritaria.

El modelo muestra una asimetría sutil pero interpretable, donde el recall más alto en NEGATIVO (0.90) que en POSITIVO (0.87), lo que significa que, proporcionalmente, Naive Bayes detecta mejor las reseñas negativas que las positivas, probablemente porque los términos negativos identificados en el EDA (*not*, *do not*, *did not*) son marcadores y menos ambiguos que los términos positivos (*good*, *great*), que también pueden aparecer dentro de negaciones ("not good") sin que el modelo logre neutralizar correctamente ese contexto.

### Modelo DistilBERT 

**Curvas de entrenamiento**, sobre el subconjunto reducido de validación, 1.000 ejemplos:

| Época | Loss entrenamiento | Loss validación | Accuracy | F1-macro |
|---|---|---|---|---|
| 1 | 1.4928 | 0.3367 | 0.9180 | 0.9180 |
| 2 | 0.7299 | 0.3580 | 0.9270 | 0.9270 |

<img width="691" height="394" alt="image" src="https://github.com/user-attachments/assets/6d980f1a-8b53-4e3c-ae3c-d133c89853de" />

<img width="631" height="395" alt="image" src="https://github.com/user-attachments/assets/0b4e71bf-4703-41ae-88b3-9db48de149bb" />

se observan dos señales que describen un entrenamiento y no un caso de overfitting, por un lado, el training loss cae fuertemente entre época 1 y 2 de 1.49 a 0.73, lo cual es esperable dado que el modelo está ajustando sus pesos al dominio de reseñas de Amazon. 

Por otro lado, el validation loss se mantiene prácticamente estable e incluso sube levemente de 0.337 a 0.358, mientras que el F1-macro de validación continúa mejorando de 0.918 a 0.927, esta combinación es un patrón conocido en fine-tuning de Transformers, el modelo sigue ganando confianza y separación entre clases aunque la pérdida de entropía cruzada ya no baje de forma proporcional. 

La razón concreta por la que se usó `f1_macro` y no `loss` como criterio para `early_stopping` y `load_best_model_at_end`,  monitorear solo el loss habría detenido el entrenamiento antes de tiempo, perdiendo la mejora real de clasificación que ocurrió en la época 2.

**Evaluación en el set de validación completo (9.000 ejemplos):**

| Métrica | Valor |
|---|---|
| Accuracy | 0.9293 |
| Precisión macro | 0.9294 |
| Recall macro | 0.9293 |
| F1 macro | 0.9293 |
| F1 weighted | 0.9293 |
| ROC-AUC | 0.9758 |
 
Esto nos demuestra de que el desempeño del modelo no depende del subconjunto sobre el que se mida, sino que demuestra una capacidad de generalización estable dentro del propio dominio de validación. 

El ROC-AUC de 0.9758 indica, que el modelo tiene un poder discriminativo casi óptimo entre clases independientemente del umbral de decisión usado, mientras que el 97,6 % de los pares aleatorios, asigna una probabilidad de "positivo" mayor al ejemplo realmente positivo.

**Evaluación final en test con 15.000 ejemplos:**

| Clase | Precisión | Recall | F1-score | Soporte |
|---|---|---|---|---|
| NEGATIVO | 0.94 | 0.92 | 0.93 | 7.483 |
| POSITIVO | 0.92 | 0.94 | 0.93 | 7.517 |

**Accuracy global:** 0.928 , **F1-macro:** 0.928 , **F1-weighted:** 0.928 , **ROC-AUC:** 0.97

**Matriz de confusión (test):**

| | Predicha NEG | Predicha POS |
|---|---|---|
| **Real NEG** | 6.880 | 603 |
| **Real POS** | 477 | 7.040 |

Normalizada: 92 % de los negativos y 94 % de los positivos son clasificados correctamente.

<img width="535" height="455" alt="image" src="https://github.com/user-attachments/assets/f2f05a1c-6ba0-4d1d-96c6-da7e32ab37df" />


<img width="548" height="455" alt="image" src="https://github.com/user-attachments/assets/2bc697f2-6d6b-4867-8340-a280fe113f50" />

El punto más importante de esta tabla es la coherencia entre validación y test, donde el F1-macro pasa de 0.9293 a 0.9280, una diferencia de apenas 0.0013, en cuanto a los tipos de error el modelo comete 603 falsos positivos (negativos clasificados como positivos) y 477 falsos negativos (positivos clasificados como negativos).

### Comparación de modelos

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---|---|---|---|
| TF-IDF + MultinomialNB | 0.8877 | 0.8880 | 0.8878 | 0.8877 | 0.8877 |
| **DistilBERT (fine-tuned)** | **0.9280** | **0.9281** | **0.9280** | **0.9280** | **0.9280** |
| **Mejora absoluta** | **+4.03 pts** | **+4.01 pts** | **+4.02 pts** | **+4.03 pts** | **+4.03 pts** |

<img width="567" height="455" alt="image" src="https://github.com/user-attachments/assets/cddbed2c-6e69-4a34-b469-04e91d2f4b21" />

<img width="826" height="374" alt="image" src="https://github.com/user-attachments/assets/3600a86d-414a-4854-9a29-4b2976d0c3bb" />

DistilBERT supera al baseline en 4 puntos de F1-macro (0.928 vs. 0.888), lo cual descarta que la mejora se deba a un efecto puntual de una sola métrica. Este resultado es más notable de lo que parece a simple vista por tres razones concretas:

DistilBERT fue afinado con solo 4.000 ejemplos, frente a los 51.000 que usó el baseline. 
 
El EDA había señalado que la señal más fuerte estaba en construcciones que dependen del orden ("do not", "did not", "if you") 

La curva ROC-AUC de DistilBERT frente a la del baseline confirma la ventaja no solo en el punto de corte por defecto.

## Conclusiones.
A lo largo del desarrollo del proyecto sobre **Clasificación de Sentimientos en Reseñas de Producto**
se puede rescatar que DistilBERT supero en la mayor parte de las métricas que fueron evaluadas,
a pesar de que fue entrenado con una limitante de los datos de la base principal, por limitantes computacionales.

Tambien cabe destacar que EDA fue un pilar importante para llegar a la elección objetiva de la arquitectura del proyecto
donde en el conjundo de datos de negaciones recomendaba que un modelo sensible al orden podria tener 
una ventaja sobre el modelo de Naive Bayes.

Por otro lado, el baseline dado a su eficiencia computacional fue un punto eficiente para la comparación de lo modelos, junto con las estrategias de regularización,
que impactaron de forma positiva para poder evitar overfitting, logrando demostrar un control de entrenamient y validación, indicando una buena capacidad de generalización para el proyecto.































