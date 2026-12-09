# PLN1 - Desafío 4: Traductor inglés → español (seq2seq LSTM)

Desafío 4 de Procesamiento de Lenguaje Natural 1 (CEIA, FIUBA, cohorte a2610).

> ## ⚠️ MUY IMPORTANTE: pesos entrenados
> Los modelos ya entrenados (incluido el de 512 unidades, que no entra en GitHub) están en Google Drive:
> **https://drive.google.com/drive/folders/1cNR-6aXTqIArnbc7jy8bxWSsZ7sBZZit?usp=sharing**
>
> Para no reentrenar (con GPU tarda bastante), descargar el contenido de esa carpeta y ponerlo en `checkpoints/` junto al notebook. El notebook los detecta y los carga automáticamente.

Se replica el traductor encoder-decoder con LSTM visto en clase, ampliando el dataset y la longitud de las secuencias, y se analiza el impacto del número de unidades LSTM.

## Contenido

* `a2610_Desafio_4.ipynb`: notebook con el desarrollo completo, comentarios y resultados.
* `checkpoints/`: pesos entrenados e historiales de entrenamiento (Keras 64/128/256 unidades y PyTorch).
* `requirements.txt`: dependencias.

## Resumen de lo implementado

* **Datos:** `spa-eng` (Tatoeba), 60.000 pares, hasta 25 palabras por oración, vocabulario de 12.000 palabras por idioma.
* **Modelo (Keras):** Embedding (128) + LSTM en encoder y decoder, con teacher forcing. Se compara con 64, 128, 256 y 512 unidades.
* **Inferencia:** greedy y beam search. Evaluación con loss, accuracy (sin padding) y BLEU.
* **Opcionales:** versión equivalente en PyTorch y variante con embeddings GloVe preentrenados (50d) en el encoder.
* **Ejemplos:** frases de prueba relacionadas con el posgrado de IA.

## Cómo correrlo

```bash
python -m venv venv
source venv/bin/activate        # en Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter lab a2610_Desafio_4.ipynb
```

El notebook descarga solo el dataset (`spa-eng`) y los embeddings GloVe (con `gdown`) la primera vez.

Pesos guardados: si existen en `checkpoints/` se cargan en vez de reentrenar. El de 512 unidades (>100 MB) no se sube al repo: está en el Drive de arriba; si falta, se reentrena al correr el notebook. Para forzar el reentrenamiento completo, borrar la carpeta `checkpoints/`.

Los checkpoints solo son válidos con el mismo pipeline de datos (misma semilla y configuración).

## Entorno usado

Python 3.12 (WSL2 Ubuntu 24.04), TensorFlow 2.21, PyTorch 2.11 (cu128), GPU NVIDIA RTX 5080 Laptop.

Nota: con GPUs Blackwell, TensorFlow compila los kernels por JIT la primera vez, lo que puede demorar bastante.
