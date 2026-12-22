# Kids Video Pipeline

Pipeline local en Python para generar videos musicales infantiles en **1080p (16:9)** listos para YouTube, optimizado para **macOS (Apple Silicon M1/M2/M3)**.

Por cada canción, el pipeline:
1. Transcribe el audio con **Whisper** (español, con timestamps por palabra).
2. Alinea los subtítulos con tu archivo `.srt` (si existe) para evitar errores de ortografía y genera subtítulos karaoke `.ass` de **máximo 2 líneas por pantalla**.
3. Usa la portada (si existe) como primera escena y referencia visual para generar las demás escenas con **FLUX.2 [Klein] 4B** (con prompts refinados localmente con **Qwen2.5-1.5B-Instruct**).
4. Ensambla con **FFmpeg** aplicando movimientos de cámara, transiciones suaves, realce de color, audio normalizado a **-14 LUFS**, y guarda una copia limpia (`_clean.mp4`), el archivo de subtítulos editable (`.ass`) y el video final (`.mp4`).

---

## 1. Instalación

### Requisitos previos
- **macOS con Apple Silicon** (recomendado 16 GB de RAM o más) y **Python 3.12**.
- **FFmpeg** instalado en el sistema (opcional; si no está en `PATH`, se usa el binario incluido en `imageio-ffmpeg`):
  ```bash
  brew install ffmpeg
  ```

### Crear entorno virtual e instalar dependencias
Desde la raíz del proyecto:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch diffusers transformers accelerate safetensors openai-whisper pillow numpy imageio-ffmpeg certifi
```

> **Nota sobre modelos de Hugging Face:** La primera vez que ejecutes el pipeline se descargarán automáticamente `black-forest-labs/FLUX.2-klein-4B`, `Qwen/Qwen2.5-1.5B-Instruct` y el modelo de Whisper (`base`). Si Hugging Face solicita autenticación para FLUX.2, inicia sesión una sola vez con:
> ```bash
> ./venv/bin/hf auth login
> ```

---

## 2. Dónde colocar las canciones a procesar

Crea **una subcarpeta por canción** dentro de `./canciones/`. El **nombre de la carpeta** se usa como título de la canción (tarjeta inicial y nombre de los archivos de salida).

```text
canciones/
└── ¡Fiesta en el granero!/
    ├── ¡Fiesta en el granero!.wav   # Obligatorio: audio (.wav o .mp3)
    ├── portada.png                  # Opcional: portada (.png, .jpg, .webp) -> escena 1 y referencia visual
    └── letra.srt                    # Opcional: letra de referencia (.srt) para ortografía/alineación
```

### Archivos de salida (`./output/`)
Por cada canción procesada se crea una subcarpeta `./output/<Nombre>/` (igual que en `./canciones/`) con **3 archivos**:

```text
output/
└── ¡Fiesta en el granero!/
    ├── ¡Fiesta en el granero!.mp4        # Video final 1080p con subtítulos karaoke quemados (listo para subir)
    ├── ¡Fiesta en el granero!_clean.mp4  # Video completo sin subtítulos (para corregir subtítulos en segundos)
    └── ¡Fiesta en el granero!.ass        # Archivo de subtítulos karaoke editable
```

El progreso de las canciones ya procesadas se registra en `estado.json`. Los archivos temporales de `./temp/` se limpian automáticamente al finalizar.

---

## 3. Uso básico

Procesar la siguiente canción pendiente en `./canciones/`:

```bash
./venv/bin/python pipeline.py
```

Procesar hasta 3 canciones seguidas:

```bash
./venv/bin/python pipeline.py --limit 3
```

Procesar solo una canción específica por nombre (subcadena):

```bash
./venv/bin/python pipeline.py --cancion "granero"
```

---

## 4. Listado de comandos y opciones disponibles

| Opción | Default | Descripción |
| --- | --- | --- |
| `--limit N` | `1` | Número máximo de canciones pendientes a procesar en esta ejecución. |
| `--cancion TEXTO` | `None` | Filtra por subcadena del nombre de la canción/carpeta para procesar solo esa (ej. `--cancion "vocales"`). |
| `--canciones-dir RUTA` | `./canciones` | Carpeta raíz que contiene una subcarpeta por cada canción. |
| `--output-dir RUTA` | `./output` | Carpeta raíz donde se crea una subcarpeta por canción con `<Nombre>.mp4`, `<Nombre>_clean.mp4` y `<Nombre>.ass`. |
| `--temp-dir RUTA` | `./temp` | Carpeta temporal para imágenes intermedias (se limpia al terminar). |
| `--estado RUTA` | `./estado.json` | Archivo JSON que controla qué canciones ya fueron procesadas. |
| `--reprocess` | `False` | Vuelve a procesar completamente una canción (incluyendo generación de imágenes con FLUX) aunque ya esté marcada como `completado` en `estado.json`. |
| `--rehacer-subtitulos` *(alias `--burn-subtitles`)* | `False` | **Modo rápido:** vuelve a quemar el archivo `.ass` sobre `<Nombre>_clean.mp4` sin ejecutar Whisper, LLM ni FLUX. |
| `--regenerar-ass` | `False` | Usado junto a `--rehacer-subtitulos`: vuelve a ejecutar Whisper y realinea contra el `.srt` de la carpeta de la canción para reconstruir el `.ass` antes de quemarlo sobre `_clean.mp4`. |
| `--whisper-model MODELO` | `base` | Modelo de `openai-whisper` a usar (`tiny`, `base`, `small`, `medium`, `large`). |
| `--image-model MODELO` *(alias `--sd-model`)* | `black-forest-labs/FLUX.2-klein-4B` | Modelo local de generación de imágenes. |
| `--steps N` *(alias `--sd-steps`)* | `4` | Pasos de inferencia por escena en el generador de imágenes. |
| `--guidance-scale FLOAT` | `1.0` | Escala de guía (*guidance scale*) del generador de imágenes. |
| `--width PX` | `1024` | Ancho de las imágenes generadas (múltiplo de 16). |
| `--height PX` | `576` | Alto de las imágenes generadas (múltiplo de 16). |
| `--prompt-llm MODELO` | `Qwen/Qwen2.5-1.5B-Instruct` | LLM local usado para enriquecer los prompts visuales de cada escena. |
| `--no-llm` | `False` | Desactiva el refinamiento de prompts con el LLM local. |
| `--attention-slicing` | `False` | Activa `enable_attention_slicing('auto')` si necesitas reducir aún más el uso de memoria (puede aumentar levemente la latencia). |

---

## 5. Cómo reprocesar un video al cambiar la letra (sin regenerar FLUX)

Gracias a que el pipeline guarda `output/<Nombre>/<Nombre>_clean.mp4` y `output/<Nombre>/<Nombre>.ass`, **no necesitas volver a generar las imágenes con FLUX** cuando corriges subtítulos. Tienes dos formas según lo que quieras cambiar:

### Opción A: Editar directamente el archivo `.ass` (más rápida, ~10–15 segundos)
Ideal para corregir palabras mal escritas, tildes, signos de exclamación, saltos de línea (`\N`) o ajustar algún tiempo puntual.

1. Abre y edita `output/<Nombre>/<Nombre>.ass` (por ejemplo `output/!Fiesta en el granero!/!Fiesta en el granero!.ass`).
2. Guarda los cambios.
3. Ejecuta el modo rápido para re-quemar los subtítulos sobre el video limpio:
   ```bash
   ./venv/bin/python pipeline.py --rehacer-subtitulos --cancion "granero"
   ```
   *(Si omites `--cancion`, re-quema todos los `*_clean.mp4` que existan en `output/<Nombre>/`).*

### Opción B: Cambiar o agregar el archivo `.srt` en la carpeta de la canción
Ideal si cambiaste gran parte de la letra o agregaste el `.srt` después de haber generado el video.

1. Coloca o actualiza el archivo `.srt` dentro de `canciones/<Nombre>/`.
2. Ejecuta:
   ```bash
   ./venv/bin/python pipeline.py --rehacer-subtitulos --regenerar-ass --cancion "granero"
   ```
   - Si el `.srt` **tiene tiempos reales** (`HH:MM:SS,mmm --> HH:MM:SS,mmm`), se usan directamente sus textos y tiempos para generar el karaoke `.ass` (**sin ejecutar Whisper**, ni LLM ni FLUX).
   - Si el `.srt` es solo texto plano sin tiempos, ejecuta Whisper y alinea el texto contra tu archivo antes de re-quemar sobre `output/<Nombre>/<Nombre>_clean.mp4`.

### ¿Cuándo usar `--reprocess`?
Usa `--reprocess` únicamente si quieres **volver a generar las ilustraciones con FLUX** (por ejemplo, si cambiaste la portada o el audio):

```bash
./venv/bin/python pipeline.py --reprocess --cancion "granero"
```
