#!/usr/bin/env python3
"""
Pipeline profesional para generar videos musicales infantiles 1080p (16:9)
listos para YouTube a partir de carpetas por canción en ./canciones/,
optimizado para macOS (Apple Silicon M1).

Estructura esperada en ./canciones/:
  ./canciones/<Nombre de la Canción>/
    - *.wav o *.mp3              (obligatorio: audio de la canción)
    - *.png / *.jpg / *.webp ... (opcional: portada -> primera escena y referencia de estilo/colores/personajes)
    - *.srt                      (opcional: letra de referencia para alinear subtítulos)

Flujo por canción:
1. Transcribe con openai-whisper (base, español, word_timestamps=True).
2. Genera subtítulos .ass estilo karaoke infantil (resaltado palabra por palabra,
   animación pop-in y tarjeta de título inicial usando el nombre de la carpeta).
3. Si hay portada, la usa como escena 1 y como imagen de referencia en FLUX.2 [Klein] 4B
   para mantener colores, estilo y personajes en las escenas siguientes (cada 6-8s).
4. Ensambla con FFmpeg: 4 movimientos de cámara (zoom-in, zoom-out, pan izq->der,
   pan der->izq), transiciones variadas (fade, dissolve, smoothleft, circleopen, etc.),
   realce de color, fade-in/out, subtítulos quemados y audio normalizado (-14 LUFS),
   guardando todo ordenado en ./output/<Nombre de la Canción>/.
5. Limpia ./temp/ y actualiza estado.json.
"""

from __future__ import annotations

import argparse
import certifi
import difflib
import gc
import json
import logging
import os
import re
import resource
import shutil
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
import torch
import whisper
from diffusers import (
    DPMSolverMultistepScheduler,
    Flux2KleinPipeline,
    StableDiffusionPipeline,
)
from PIL import Image, ImageDraw, ImageOps
from transformers import AutoModelForCausalLM, AutoTokenizer

SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav"}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SUPPORTED_SUBTITLE_EXTENSIONS = {".srt"}
DEFAULT_REFERENCE_MAX_AREA = 768 * 512

DEFAULT_IMAGE_MODEL = "black-forest-labs/FLUX.2-klein-4B"
DEFAULT_SD_MODEL = DEFAULT_IMAGE_MODEL
DEFAULT_PROMPT_LLM = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_INFERENCE_STEPS = 4
DEFAULT_GUIDANCE_SCALE = 1.0
DEFAULT_IMAGE_WIDTH = 1024
DEFAULT_IMAGE_HEIGHT = 576

STYLE_PREFIX = "2D kawaii storybook illustration, wide shot"
STYLE_SUFFIX = "crisp clean lines, whimsical children's book art style"

LETTER_CHARACTER_STYLE = (
    "Each bold 3D-like letter has big cute eyes, a happy smiling face, "
    "tiny arms, and tiny legs."
)

NEGATIVE_PROMPT = (
    "human, humans, person, people, child, children, kid, kids, boy, girl, baby, "
    "man, woman, human face, realistic hands, watermark, signature, logo, subtitles, "
    "blurry, low quality, ugly, deformed, scary, dark, horror, realistic photo, monochrome"
)

XFADE_TRANSITIONS = [
    "fade",
    "dissolve",
    "smoothleft",
    "circleopen",
    "smoothright",
    "fadewhite",
]

# Patrones de frases/contextos específicos con composición espacial rica para FLUX.2
PHRASE_TO_ENGLISH_VISUALS: list[tuple[str, str]] = [
    (
        r"\ba[\s,]+e[\s,]+i[\s,]+o[\s,]+u\b",
        'five cute anthropomorphic smiling letter characters standing side by side in a straight line from left to right. '
        'On the far left, a pink letter "A" holding a flute. Next to it, a yellow letter "E" playing an acoustic guitar. '
        'In the center, a blue letter "I" playing a colorful xylophone. Next to it, an orange letter "O" blowing a golden trumpet. '
        'On the far right, a green letter "U" playing a small drum',
    ),
    (
        r"\bcinco amigas\b",
        'five cute anthropomorphic smiling letter characters holding hands and dancing joyfully side by side from left to right: '
        'a pink letter "A", a yellow letter "E", a blue letter "I", an orange letter "O", and a green letter "U" surrounded by floating musical notes and sparkles',
    ),
    (
        r"\b(viene la a|la letra a|vocal a)\b",
        'a cute anthropomorphic pink letter "A" walking cheerfully in the center wearing two bright little sneakers, '
        'opening its smiling mouth wide in a playful laugh while floating musical notes and pastel stars sparkle around it',
    ),
    (
        r"\b(lleg[oó] la e|la letra e|vocal e)\b",
        'a cute anthropomorphic yellow letter "E" standing cheerfully on the left holding a warm steaming mug of cocoa with a tiny heart, '
        'while on the right a cute pastel baby elephant balances playfully upside down with big joyful eyes',
    ),
    (
        r"\b(flaca la i|la letra i|vocal i)\b",
        'a tall slim cute anthropomorphic blue letter "I" with a glowing pastel dot floating above its head standing happily in the center, '
        'laughing next to a cute smiling green cartoon worm resting on a bright leaf on the right',
    ),
    (
        r"\b(gorda viene la o|viene la o|la letra o|vocal o)\b",
        'a round chubby cute anthropomorphic orange letter "O" rolling playfully across the center like a bouncy beach ball, '
        'with colorful pastel frosted cupcakes on a small table to the left and gentle swirling breeze ribbons to the right',
    ),
    (
        r"\b(final la u|la u\b|la letra u|vocal u)\b",
        'a cute anthropomorphic green letter "U" wearing a fluffy pink ballet tutu jumping a colorful rainbow jump rope in the center, '
        'while on the right a cute friendly cartoon wolf cub howls happily with musical notes floating above it',
    ),
    (
        r"\bdos patitas\b",
        'a cute anthropomorphic pink letter "A" wearing two bright little sneakers walking cheerfully from left to right with playful motion sparkles',
    ),
    (
        r"\btomando caf[eé]\b",
        'a cute anthropomorphic yellow letter "E" happily holding a steaming pastel mug of hot cocoa with a marshmallow heart, surrounded by cozy sparkles',
    ),
    (
        r"\bmira al rev[eé]s\b",
        'a playful cute cartoon baby elephant balancing upside down on the right while a smiling yellow letter "E" dances cheerfully on the left',
    ),
    (
        r"\bsaltando la cuerda\b",
        'a cute anthropomorphic green letter "U" in a fluffy pink ballet tutu joyfully jumping a colorful rainbow rope in the center',
    ),
    (
        r"\b(a[uú]lla el lobito|lobito)\b",
        'a cute friendly cartoon wolf cub sitting on the left howling happily at a glowing crescent moon, while a smiling green letter "U" cheers on the right',
    ),
    (
        r"\bmucho postre\b",
        'a chubby smiling orange letter "O" standing happily beside a pastel table full of colorful frosted cupcakes, strawberry cake, and cute smiling donuts',
    ),
    (
        r"\bun bal[oó]n\b",
        'a round smiling orange letter "O" bouncing playfully beside a big colorful striped beach ball with motion sparkles',
    ),
    (
        r"\buna lombriz\b",
        'a tall smiling blue letter "I" standing beside a cute pastel cartoon worm wearing a tiny bow on a bright green leaf',
    ),
    (
        r"\bse arruga la nariz\b",
        'a tall smiling blue letter "I" giggling joyfully next to a cute pastel bunny mascot making a funny cute wiggling nose expression',
    ),
    (
        r"\bvamos a leer\b",
        'five cute smiling anthropomorphic letters "A", "E", "I", "O", and "U" gathered around colorful open picture books with floating golden stars and musical notes',
    ),
    (
        r"\b(las vocales|vocales)\b",
        'five cute anthropomorphic smiling letter characters standing side by side in a straight line from left to right. '
        'On the far left, a pink letter "A" waving cheerfully. Next to it, a yellow letter "E" jumping joyfully. '
        'In the center, a blue letter "I" smiling brightly. Next to it, an orange letter "O" cheering with confetti. '
        'On the far right, a green letter "U" dancing happily with floating musical notes',
    ),
]

# Diccionario de palabras clave en español -> elementos visuales en inglés
SPANISH_TO_ENGLISH_VISUALS: dict[str, str] = {
    "sol": "smiling golden sun in a bright blue sky",
    "luna": "friendly glowing crescent moon with twinkling stars",
    "estrella": "sparkling golden stars in a dreamy night sky",
    "estrellas": "sparkling golden stars in a dreamy night sky",
    "cielo": "fluffy white clouds in a cheerful sky",
    "nube": "soft fluffy smiling clouds",
    "nubes": "soft fluffy smiling clouds",
    "lluvia": "gentle colorful raindrops and cute umbrellas",
    "viento": "gentle swirling breeze with floating colorful leaves",
    "arcoiris": "vibrant pastel rainbow over green hills",
    "arcoíris": "vibrant pastel rainbow over green hills",
    "mar": "calm turquoise ocean with playful waves",
    "agua": "sparkling blue river and splashes",
    "bosque": "magical sunny forest with friendly trees",
    "árbol": "big lush green tree with blossoms",
    "arbol": "big lush green tree with blossoms",
    "flor": "colorful blooming wildflowers in a meadow",
    "flores": "colorful blooming wildflowers in a meadow",
    "jardín": "sunny colorful garden with butterflies",
    "jardin": "sunny colorful garden with butterflies",
    "montaña": "rolling pastel green mountains",
    "montañas": "rolling pastel green mountains",
    "casa": "cozy colorful storybook cottage",
    "salón": "bright colorful preschool playroom with soft rugs and toys",
    "salon": "bright colorful preschool playroom with soft rugs and toys",
    "escuela": "cheerful colorful little schoolhouse",
    "tren": "cute colorful toy train chugging along hills",
    "barco": "cute wooden sailboat on gentle waves",
    "avión": "cute little airplane flying through fluffy clouds",
    "avion": "cute little airplane flying through fluffy clouds",
    "carro": "cute colorful cartoon car on a country road",
    "auto": "cute colorful cartoon car on a country road",
    "bici": "cute bright pastel cartoon bicycle with a wicker flower basket",
    "bicicleta": "cute bright pastel cartoon bicycle with a wicker flower basket",
    "perro": "adorable playful puppy wagging its tail",
    "perrito": "adorable playful puppy wagging its tail",
    "gato": "cute fluffy kitten playing with yarn",
    "gatito": "cute fluffy kitten playing with yarn",
    "vaca": "friendly spotted cow in a sunny pasture",
    "vaquita": "friendly spotted cow in a sunny pasture",
    "pato": "cute yellow duckling splashing in a pond",
    "patito": "cute yellow duckling splashing in a pond",
    "pollo": "fluffy little yellow chick",
    "pollito": "fluffy little yellow chick",
    "gallina": "friendly fluffy hen on a sunny farm",
    "gallo": "colorful cheerful rooster at sunrise",
    "conejo": "cute fluffy bunny with floppy ears",
    "conejito": "cute fluffy bunny with floppy ears",
    "oso": "friendly cuddly teddy bear",
    "osito": "friendly cuddly teddy bear",
    "elefante": "cute baby elephant smiling playfully",
    "león": "friendly smiling baby lion with golden mane",
    "leon": "friendly smiling baby lion with golden mane",
    "mono": "playful cute little monkey swinging on vines",
    "monito": "playful cute little monkey swinging on vines",
    "pez": "colorful happy fish swimming in clear water",
    "peces": "colorful happy fish swimming with bubbles",
    "mariposa": "colorful butterflies fluttering over flowers",
    "mariposas": "colorful butterflies fluttering over flowers",
    "pájaro": "cute little songbird on a branch",
    "pajaro": "cute little songbird on a branch",
    "pajarito": "cute little songbird on a branch",
    "abeja": "cute smiling bumblebee near flowers",
    "rana": "happy green frog sitting on a lily pad",
    "ranita": "happy green frog sitting on a lily pad",
    "lombriz": "cute smiling colorful cartoon worm waving happily",
    "lobito": "cute friendly cartoon wolf cub smiling",
    "oveja": "fluffy white sheep in a green meadow",
    "caballo": "friendly brown pony running in a meadow",
    "cerdo": "cute happy pink piglet on a farm",
    "cerdito": "cute happy pink piglet on a farm",
    "ratón": "cute tiny mouse with big ears",
    "raton": "cute tiny mouse with big ears",
    "tortuga": "cute smiling little turtle",
    "niño": "cute smiling pastel teddy bear toy playing outdoors",
    "niña": "cute smiling bunny toy dancing with colorful ribbons",
    "niños": "cute colorful animated animal toys playing and singing together",
    "mamá": "big fluffy pastel duck cuddling a tiny yellow duckling",
    "mama": "big fluffy pastel duck cuddling a tiny yellow duckling",
    "papá": "friendly big teddy bear playing with a little toy bear",
    "papa": "friendly big teddy bear playing with a little toy bear",
    "bebé": "adorable tiny baby chick hatching with a happy smile",
    "bebe": "adorable tiny baby chick hatching with a happy smile",
    "familia": "cute smiling animal family together in a cozy cottage",
    "amigo": "two cute smiling plush animal friends together",
    "amigos": "cute smiling cartoon animal friends dancing together",
    "amigas": "cute smiling cartoon star and cloud friends dancing together",
    "cantar": "cute singing bird and floating colorful musical notes",
    "canta": "cute singing bird and floating colorful musical notes",
    "bailar": "cute dancing toy blocks and colorful floating ribbons",
    "baila": "cute dancing toy blocks and colorful floating ribbons",
    "saltar": "happy bouncy cartoon bunnies jumping joyfully in a park",
    "salta": "happy bouncy cartoon bunnies jumping joyfully in a park",
    "saltando": "cute kawaii bunny jumping rope joyfully",
    "cuerda": "colorful rainbow jump rope spinning with sparkles",
    "tutú": "cute pink fluffy ballet tutu on a smiling bunny toy",
    "tutu": "cute pink fluffy ballet tutu on a smiling bunny toy",
    "postre": "sweet colorful pastel cupcakes and smiling cake",
    "café": "cozy steaming colorful kawaii mug of hot cocoa",
    "cafe": "cozy steaming colorful kawaii mug of hot cocoa",
    "balón": "big colorful bouncy beach ball with a cute smile",
    "balon": "big colorful bouncy beach ball with a cute smile",
    "rueda": "playful rolling round ball with motion sparkles",
    "boca": "cute kawaii smiling plush character laughing happily",
    "nariz": "cute smiling bunny character wiggling its little nose",
    "dormir": "peaceful cozy toy room with glowing stars outside the window",
    "duerme": "peaceful cozy toy room with glowing stars outside the window",
    "sueño": "dreamy pastel clouds and sleeping smiling crescent moon",
    "soñar": "dreamy pastel clouds and sleeping smiling crescent moon",
    "jugar": "colorful wooden toys, balls and plush animals in a sunny room",
    "juega": "colorful wooden toys, balls and plush animals in a sunny room",
    "correr": "cute playful puppies running happily through a sunny meadow",
    "reír": "cute smiling cartoon clouds and stars surrounded by confetti",
    "risa": "cute smiling cartoon clouds and stars surrounded by confetti",
    "jajaja": "joyful smiling cartoon stars and colorful confetti sparkles",
    "mano": "cute colorful cartoon star waving cheerfully",
    "manos": "cute colorful toy mascots celebrating with musical notes",
    "corazón": "warm glowing pastel kawaii hearts with happy faces",
    "corazon": "warm glowing pastel kawaii hearts with happy faces",
    "fiesta": "festive colorful balloons, cupcakes and bunting flags",
    "cumpleaños": "colorful birthday cake with glowing candles and balloons",
    "navidad": "cozy snowy village with twinkling lights and gift boxes",
    "granja": "sunny red barn and green farm hills",
    "vocales": "five cute colorful kawaii cartoon mascots dancing in a rainbow playroom",
    "vocal": "cute colorful kawaii cartoon mascot smiling brightly",
    "letras": "colorful wooden toy blocks and open picture book",
    "leer": "colorful smiling open storybooks with floating stars and sparkles",
    "aprender": "colorful wooden puzzle blocks, crayons and open picture books",
    "uno": "one happy jumping bunny holding a golden star",
    "dos": "two cute playful puppies dancing together",
    "tres": "three colorful songbirds singing on a branch",
    "contar": "colorful floating pastel balloons and cute smiling toy cubes",
    "números": "cute kawaii colorful toy blocks and balloons with stars",
    "numeros": "cute kawaii colorful toy blocks and balloons with stars",
}

FALLBACK_SCENES = [
    "cute singing bird and floating colorful musical notes in a sunny meadow",
    "cute forest animals dancing together under a pastel rainbow",
    "whimsical storybook village with cozy cottages and blooming flowers",
    "smiling sun and fluffy clouds over rolling green hills with butterflies",
    "playful woodland animal toys having a joyful picnic in a bright clearing",
]

PASTEL_PALETTES = [
    ((255, 223, 186), (186, 225, 255)),
    ((255, 209, 220), (255, 244, 189)),
    ((193, 240, 219), (189, 224, 254)),
    ((226, 209, 249), (255, 218, 224)),
    ((253, 236, 166), (202, 240, 248)),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("kids_video_pipeline")


@dataclass
class SongVisualBible:
    theme_name: str
    world_setting: str
    color_harmony: str
    art_style: str
    fallback_subjects: list[str]
    base_seed: int
    character_notes: str = ""


@dataclass
class WordTiming:
    word: str
    start: float
    end: float


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)


@dataclass
class Scene:
    index: int
    start: float
    end: float
    text: str
    prompt: str
    image_path: Path | None = None

    @property
    def duration(self) -> float:
        return max(0.5, self.end - self.start)


@dataclass
class SongPackage:
    name: str
    folder_path: Path
    audio_path: Path
    cover_path: Path | None = None
    srt_path: Path | None = None


def discover_song_packages(canciones_dir: Path) -> list[SongPackage]:
    """
    Escanea subcarpetas dentro de ./canciones/.
    Cada subcarpeta representa una canción cuyo nombre es el nombre de la carpeta:
    - Audio (.wav / .mp3): obligatorio.
    - Portada (.png / .jpg / .jpeg / .webp / .bmp): opcional.
    - Subtítulos (.srt): opcional.
    """
    if not canciones_dir.exists():
        return []

    packages: list[SongPackage] = []
    for folder in sorted(canciones_dir.iterdir(), key=lambda p: p.name.lower()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue

        files = sorted(
            (p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")),
            key=lambda p: p.name.lower(),
        )
        audio_files = [p for p in files if p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS]
        if not audio_files:
            logger.warning(
                "Carpeta '%s' ignorada: no contiene ningún archivo .wav o .mp3.",
                folder.name,
            )
            continue

        if len(audio_files) > 1:
            logger.warning(
                "Carpeta '%s' tiene varios audios; se usará '%s'.",
                folder.name,
                audio_files[0].name,
            )
        audio_path = audio_files[0]

        image_files = [p for p in files if p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS]
        cover_path = image_files[0] if image_files else None
        if len(image_files) > 1:
            logger.warning(
                "Carpeta '%s' tiene varias imágenes; se usará '%s' como portada.",
                folder.name,
                cover_path.name,
            )

        srt_files = [p for p in files if p.suffix.lower() in SUPPORTED_SUBTITLE_EXTENSIONS]
        srt_path = srt_files[0] if srt_files else None
        if len(srt_files) > 1:
            logger.warning(
                "Carpeta '%s' tiene varios .srt; se usará '%s'.",
                folder.name,
                srt_path.name,
            )

        packages.append(
            SongPackage(
                name=folder.name,
                folder_path=folder,
                audio_path=audio_path,
                cover_path=cover_path,
                srt_path=srt_path,
            )
        )

    return packages


def get_ffmpeg_exe() -> str:
    """Devuelve la ruta al ejecutable de ffmpeg (PATH o imageio-ffmpeg)."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_estado(estado_path: Path) -> dict[str, Any]:
    """Carga estado.json o inicializa una estructura vacía si no existe."""
    if estado_path.exists():
        try:
            with estado_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "canciones" in data:
                return data
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("No se pudo leer %s (%s); se inicializará nuevo.", estado_path, exc)
    return {"canciones": {}, "ultima_actualizacion": None}


def save_estado(estado_path: Path, state: dict[str, Any]) -> None:
    """Guarda estado.json de forma atómica."""
    state["ultima_actualizacion"] = datetime.now(timezone.utc).isoformat()
    tmp_path = estado_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, estado_path)


def decode_audio_16k(audio_path: Path, ffmpeg_exe: str) -> tuple[np.ndarray, float]:
    """
    Decodifica un archivo .mp3 o .wav a mono 16kHz float32 usando ffmpeg
    y devuelve (samples, duración_en_segundos).
    """
    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(audio_path),
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Error decodificando audio {audio_path.name}: {stderr[-400:]}")

    audio = np.frombuffer(proc.stdout, np.int16).flatten().astype(np.float32) / 32768.0
    duration = len(audio) / 16000.0
    if duration <= 0.0:
        raise RuntimeError(f"El archivo {audio_path.name} no contiene audio válido.")
    return audio, duration


def transcribe_audio(
    audio_path: Path,
    ffmpeg_exe: str,
    model: whisper.Whisper,
    language: str = "es",
    initial_prompt: str | None = None,
) -> tuple[list[Segment], float]:
    """Transcribe el audio con Whisper (incluyendo timestamps por palabra para karaoke)."""
    audio, duration = decode_audio_16k(audio_path, ffmpeg_exe)
    logger.info("Transcribiendo '%s' (%.1fs) con Whisper...", audio_path.name, duration)
    transcribe_kwargs: dict[str, Any] = {
        "language": language,
        "fp16": False,
        "word_timestamps": True,
        "verbose": False,
    }
    if initial_prompt:
        transcribe_kwargs["initial_prompt"] = initial_prompt[:800]
    result = model.transcribe(audio, **transcribe_kwargs)

    segments: list[Segment] = []
    for raw in result.get("segments", []):
        text = str(raw.get("text", "")).strip()
        start = max(0.0, float(raw.get("start", 0.0)))
        end = min(duration, float(raw.get("end", start + 1.0)))
        words: list[WordTiming] = []
        for w in raw.get("words", []) or []:
            w_text = str(w.get("word", "")).strip()
            w_start = max(start, float(w.get("start", start)))
            w_end = min(end, max(w_start + 0.05, float(w.get("end", w_start + 0.2))))
            if w_text:
                words.append(WordTiming(word=w_text, start=w_start, end=w_end))

        if text and end > start:
            segments.append(Segment(start=start, end=end, text=text, words=words))

    logger.info("Se extrajeron %d segmentos de subtítulos.", len(segments))
    return segments, duration


def format_ass_timestamp(seconds: float) -> str:
    """Convierte segundos a formato ASS H:MM:SS.cc."""
    seconds = max(0.0, seconds)
    total_cs = int(round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _clean_ass_piece(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().replace("{", "(").replace("}", ")").replace("\\", "")


def _normalize_word_for_match(word: str) -> str:
    """Normaliza una palabra (sin tildes ni puntuación, minúsculas) para alineación."""
    decomposed = unicodedata.normalize("NFD", word.lower())
    without_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9ñ]+", "", without_accents)


def _flatten_segment_words(segments: list[Segment]) -> list[WordTiming]:
    """Extrae una lista plana y ordenada de WordTiming desde los segmentos de Whisper."""
    all_words: list[WordTiming] = []
    for seg in segments:
        if seg.words:
            for wt in seg.words:
                w = _clean_ass_piece(wt.word)
                if w:
                    all_words.append(WordTiming(word=w, start=wt.start, end=max(wt.start + 0.05, wt.end)))
        else:
            raw_words = [w for w in _clean_ass_piece(seg.text).split(" ") if w]
            if not raw_words:
                continue
            total_chars = sum(max(1, len(w)) for w in raw_words)
            span = max(0.1, seg.end - seg.start)
            cur = seg.start
            for w in raw_words:
                w_dur = span * (max(1, len(w)) / total_chars)
                all_words.append(WordTiming(word=w, start=cur, end=cur + w_dur))
                cur += w_dur
    return all_words


def align_words_with_reference_lyrics(
    whisper_words: list[WordTiming],
    reference_lines: list[str],
    duration: float,
) -> list[WordTiming]:
    """
    Alinea las palabras y tiempos de Whisper contra la letra oficial en ./letras/
    para corregir errores de ortografía/transcripción conservando los tiempos del canto.
    """
    if not whisper_words or not reference_lines:
        return whisper_words

    ref_words = [
        _clean_ass_piece(w)
        for line in reference_lines
        for w in line.split()
        if _clean_ass_piece(w)
    ]
    if not ref_words:
        return whisper_words

    w_norm = [_normalize_word_for_match(wt.word) for wt in whisper_words]
    r_norm = [_normalize_word_for_match(w) for w in ref_words]

    matcher = difflib.SequenceMatcher(None, w_norm, r_norm, autojunk=False)
    ratio = matcher.ratio()
    if ratio < 0.25:
        logger.warning(
            "La letra de referencia coincide poco con Whisper (ratio=%.2f); "
            "se mantienen los subtítulos transcritos por Whisper.",
            ratio,
        )
        return whisper_words

    def _distribute_span(words_slice: list[str], span_start: float, span_end: float) -> list[WordTiming]:
        span_start = max(0.0, span_start)
        span_end = min(duration, max(span_start + 0.06 * len(words_slice), span_end))
        total_weight = sum(max(1, len(_normalize_word_for_match(w)) or len(w)) for w in words_slice)
        span = max(0.06 * len(words_slice), span_end - span_start)
        out: list[WordTiming] = []
        cursor = span_start
        for w in words_slice:
            weight = max(1, len(_normalize_word_for_match(w)) or len(w))
            w_dur = max(0.05, span * (weight / total_weight))
            out.append(WordTiming(word=w, start=cursor, end=min(duration, cursor + w_dur)))
            cursor += w_dur
        return out

    aligned: list[WordTiming] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                wt = whisper_words[i1 + offset]
                aligned.append(WordTiming(word=ref_words[j1 + offset], start=wt.start, end=wt.end))
        elif tag == "replace":
            span_start = whisper_words[i1].start
            span_end = whisper_words[i2 - 1].end
            aligned.extend(_distribute_span(ref_words[j1:j2], span_start, span_end))
        elif tag == "insert":
            prev_end = aligned[-1].end if aligned else (whisper_words[i1 - 1].end if i1 > 0 else 0.0)
            next_start = whisper_words[i1].start if i1 < len(whisper_words) else duration
            if next_start - prev_end < 0.08 * (j2 - j1):
                next_start = min(duration, prev_end + 0.22 * (j2 - j1))
            aligned.extend(_distribute_span(ref_words[j1:j2], prev_end, next_start))
        elif tag == "delete":
            # Palabra extra/alucinada por Whisper que no está en la letra oficial
            continue

    if not aligned:
        return whisper_words

    # Garantizar orden temporal monótono sin solapamientos negativos
    for idx in range(len(aligned)):
        if idx > 0 and aligned[idx].start < aligned[idx - 1].end:
            aligned[idx].start = aligned[idx - 1].end
        if aligned[idx].end <= aligned[idx].start:
            aligned[idx].end = min(duration, aligned[idx].start + 0.08)

    logger.info(
        "Subtítulos alineados con letra de referencia (%d palabras, similitud=%.2f).",
        len(aligned),
        ratio,
    )
    return aligned


def split_words_into_subtitle_chunks(
    words: list[WordTiming],
    max_chars_per_line: int = 38,
    max_lines: int = 2,
    max_pause_sec: float = 0.85,
) -> list[Segment]:
    """
    Divide una secuencia de palabras con timestamps en bloques de subtítulos
    de como máximo `max_lines` líneas (default: 2) y `max_chars_per_line` caracteres
    por línea, respetando pausas musicales y puntuación fuerte.
    """
    if not words:
        return []

    chunks: list[Segment] = []
    cur_words: list[WordTiming] = []
    cur_lines_count = 1
    cur_line_len = 0

    def _flush() -> None:
        nonlocal cur_words, cur_lines_count, cur_line_len
        if not cur_words:
            return
        chunks.append(
            Segment(
                start=cur_words[0].start,
                end=max(cur_words[0].start + 0.25, cur_words[-1].end),
                text=" ".join(w.word for w in cur_words),
                words=list(cur_words),
            )
        )
        cur_words = []
        cur_lines_count = 1
        cur_line_len = 0

    for wt in words:
        w_text = _clean_ass_piece(wt.word)
        if not w_text:
            continue
        w_len = len(w_text)

        if cur_words:
            prev = cur_words[-1]
            pause = wt.start - prev.end
            prev_ends_sentence = prev.word.endswith((".", "!", "?"))

            if pause > max_pause_sec:
                _flush()
            elif prev_ends_sentence and (cur_lines_count >= max_lines or cur_line_len >= int(max_chars_per_line * 0.6)):
                _flush()

        if not cur_words:
            cur_words.append(WordTiming(word=w_text, start=wt.start, end=wt.end))
            cur_lines_count = 1
            cur_line_len = w_len
            continue

        needed = cur_line_len + 1 + w_len
        if needed <= max_chars_per_line:
            cur_words.append(WordTiming(word=w_text, start=wt.start, end=wt.end))
            cur_line_len = needed
        elif cur_lines_count < max_lines:
            cur_words.append(WordTiming(word=w_text, start=wt.start, end=wt.end))
            cur_lines_count += 1
            cur_line_len = w_len
        else:
            _flush()
            cur_words.append(WordTiming(word=w_text, start=wt.start, end=wt.end))
            cur_lines_count = 1
            cur_line_len = w_len

    _flush()
    return chunks


def _format_karaoke_line(seg: Segment, max_chars: int = 38, max_lines: int = 2) -> str:
    """
    Construye una línea ASS con animación pop-in y resaltado karaoke palabra por palabra
    usando \\kf cuando hay timestamps de palabra disponibles (máximo `max_lines` líneas).
    """
    pop_tag = r"{\fad(140,140)\t(0,110,\fscx106\fscy106)\t(110,220,\fscx100\fscy100)}"
    if not seg.words:
        cleaned = _clean_ass_piece(seg.text)
        if len(cleaned) <= max_chars:
            return f"{pop_tag}{cleaned}"
        words = cleaned.split(" ")
        lines: list[str] = []
        cur: list[str] = []
        cur_len = 0
        for w in words:
            extra = len(w) + (1 if cur else 0)
            if cur and cur_len + extra > max_chars and len(lines) + 1 < max_lines:
                lines.append(" ".join(cur))
                cur = [w]
                cur_len = len(w)
            else:
                cur.append(w)
                cur_len += extra
        if cur:
            lines.append(" ".join(cur))
        return pop_tag + r"\N".join(lines[:max_lines])

    parts: list[str] = [pop_tag]
    line_len = 0
    line_count = 1
    cursor = seg.start
    for idx, wt in enumerate(seg.words):
        w_clean = _clean_ass_piece(wt.word)
        if not w_clean:
            continue
        gap_cs = max(0, int(round((wt.start - cursor) * 100)))
        dur_cs = max(8, int(round((wt.end - wt.start) * 100)))
        cursor = wt.end

        if gap_cs > 0:
            parts.append(rf"{{\k{gap_cs}}}")

        if idx > 0:
            if line_len + 1 + len(w_clean) > max_chars and line_count < max_lines:
                parts.append(r"\N")
                line_len = 0
                line_count += 1
            else:
                parts.append(" ")
                line_len += 1

        parts.append(rf"{{\kf{dur_cs}}}{w_clean}")
        line_len += len(w_clean)

    return "".join(parts)


def generate_ass_subtitles(
    segments: list[Segment],
    ass_path: Path,
    song_title: str = "",
    duration: float = 0.0,
    reference_lines: list[str] | None = None,
    max_chars_per_line: int = 38,
    max_lines: int = 2,
    preserve_segments: bool = False,
) -> list[Segment]:
    """
    Genera subtítulos .ass estilo YouTube infantil:
    - Tarjeta de título inicial (primeros 3.8s)
    - Si `preserve_segments=True` (p. ej. .srt con timestamps reales), respeta
      cada bloque y tiempo del .srt, troceando solo si un bloque supera 2 líneas.
    - Si no, alinea con `reference_lines` (si existe) y divide en pantallas de máx 2 líneas.
    - Karaoke palabra por palabra (blanco -> amarillo dorado) con borde negro grueso
    """
    # En ASS karaoke (\kf): SecondaryColour = color antes de cantar (blanco),
    # PrimaryColour = color al cantar (amarillo dorado &H0000D7FF en formato BGR).
    header = """[Script Info]
Title: Kids Music Video Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: KidsKaraoke,Arial Rounded MT Bold,68,&H0000D7FF,&H00FFFFFF,&H00181818,&H90000000,-1,0,0,0,100,100,1,0,1,7,3,2,90,90,68,1
Style: TitleCard,Arial Rounded MT Bold,86,&H0000D7FF,&H00FFFFFF,&H00181818,&H90000000,-1,0,0,0,100,100,2,0,1,8,4,8,100,100,90,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    clean_title = _clean_ass_piece(re.sub(r"[_\-]+", " ", song_title.lstrip("_")))
    if clean_title and duration >= 4.0:
        title_end = min(3.8, duration * 0.4)
        lines.append(
            f"Dialogue: 1,0:00:00.20,{format_ass_timestamp(title_end)},TitleCard,,0,0,0,,"
            rf"{{\fad(450,550)\t(0,300,\fscx104\fscy104)}}{clean_title}" + "\n"
        )

    if preserve_segments:
        subtitle_chunks: list[Segment] = []
        for seg in segments:
            seg_words = _flatten_segment_words([seg])
            if not seg_words:
                continue
            pieces = split_words_into_subtitle_chunks(
                seg_words,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
                max_pause_sec=999.0,
            )
            subtitle_chunks.extend(pieces or [seg])
    else:
        flat_words = _flatten_segment_words(segments)
        if reference_lines:
            flat_words = align_words_with_reference_lyrics(flat_words, reference_lines, duration=duration)

        subtitle_chunks = split_words_into_subtitle_chunks(
            flat_words,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
        )
    if not subtitle_chunks:
        subtitle_chunks = segments

    for seg in subtitle_chunks:
        start_str = format_ass_timestamp(seg.start)
        end_str = format_ass_timestamp(seg.end)
        karaoke_text = _format_karaoke_line(seg, max_chars=max_chars_per_line, max_lines=max_lines)
        if karaoke_text:
            lines.append(f"Dialogue: 0,{start_str},{end_str},KidsKaraoke,,0,0,0,,{karaoke_text}\n")

    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text("".join(lines), encoding="utf-8")
    logger.info(
        "Subtítulos guardados en '%s' (%d pantallas, máx %d líneas/pantalla).",
        ass_path,
        len(subtitle_chunks),
        max_lines,
    )
    return subtitle_chunks


def _parse_srt_timestamp(ts: str) -> float:
    """Convierte 'HH:MM:SS,mmm' o 'HH:MM:SS.mmm' a segundos."""
    match = re.match(r"(\d{1,2}):(\d{2}):(\d{2})[,\.](\d{1,3})", ts.strip())
    if not match:
        return 0.0
    h, m, s, ms = match.groups()
    ms_val = int(ms.ljust(3, "0")[:3])
    return int(h) * 3600 + int(m) * 60 + int(s) + ms_val / 1000.0


def load_timed_srt_segments(srt_path: Path | None) -> list[Segment]:
    """
    Si el archivo .srt contiene bloques con marcas de tiempo válidas
    (HH:MM:SS,mmm --> HH:MM:SS,mmm), devuelve la lista de Segment con
    WordTiming proporcionales por palabra para karaoke directo sin Whisper.
    Si no tiene timestamps SRT, devuelve [].
    """
    if not srt_path or not srt_path.is_file():
        return []

    raw_text = srt_path.read_text(encoding="utf-8-sig", errors="replace")
    ts_pattern = re.compile(
        r"(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})"
    )

    segments: list[Segment] = []
    lines = raw_text.splitlines()
    idx = 0
    while idx < len(lines):
        m = ts_pattern.search(lines[idx])
        if not m:
            idx += 1
            continue
        start = _parse_srt_timestamp(m.group(1))
        end = _parse_srt_timestamp(m.group(2))
        idx += 1

        text_lines: list[str] = []
        while idx < len(lines) and lines[idx].strip() != "":
            if ts_pattern.search(lines[idx]):
                break
            cleaned = re.sub(r"\[[^\]]+\]", "", lines[idx].strip())
            cleaned = re.sub(r"\([^)]+\)", "", cleaned).strip()
            if cleaned:
                text_lines.append(cleaned)
            idx += 1

        text = _clean_ass_piece(" ".join(text_lines))
        if not text or end <= start:
            continue

        raw_words = [w for w in text.split(" ") if w]
        total_weight = sum(max(1, len(_normalize_word_for_match(w)) or len(w)) for w in raw_words)
        span = max(0.1, end - start)
        words: list[WordTiming] = []
        cursor = start
        for w in raw_words:
            weight = max(1, len(_normalize_word_for_match(w)) or len(w))
            w_dur = span * (weight / total_weight)
            words.append(WordTiming(word=w, start=cursor, end=min(end, cursor + w_dur)))
            cursor += w_dur

        segments.append(Segment(start=start, end=end, text=text, words=words))

    if segments:
        logger.info(
            "Subtítulos SRT con tiempos cargados directamente desde '%s' (%d bloques).",
            srt_path.name,
            len(segments),
        )
    return segments


def load_reference_lyrics(srt_path: Path | None) -> list[str]:
    """
    Carga un archivo .srt de referencia dentro de la carpeta de la canción
    y devuelve las líneas limpias (sin etiquetas [Verse], [Chorus] ni timestamps SRT).
    """
    if not srt_path or not srt_path.is_file():
        return []

    raw_text = srt_path.read_text(encoding="utf-8", errors="replace")
    lines: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.fullmatch(r"\d+", line):
            continue
        if re.match(r"\d{2}:\d{2}:\d{2}[,\.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,\.]\d{3}", line):
            continue
        # Quitar etiquetas tipo [Intro], [Verse 1], [Chorus], (Laughing)
        line = re.sub(r"\[[^\]]+\]", "", line)
        line = re.sub(r"\([^)]+\)", "", line).strip()
        if line:
            lines.append(line)

    if lines:
        logger.info("Letra de referencia cargada desde '%s' (%d líneas).", srt_path.name, len(lines))
    return lines


def analyze_song_theme(song_title: str, full_lyrics: str) -> SongVisualBible:
    """
    Analiza la canción completa (título + letra) antes de generar escenas
    para fijar un universo visual, paleta cromática y estilo armónico único.
    """
    combined = f"{song_title} {full_lyrics}".lower()
    # Semilla base estable por canción para mantener coherencia visual
    base_seed = 1000 + (sum(ord(ch) for ch in song_title) % 9000)

    if any(k in combined for k in ("vocal", "vocales", "abecedario", "a, e, i, o, u", "leer")):
        bible = SongVisualBible(
            theme_name="Aventura de las Vocales",
            world_setting="inside a sunny magical preschool playroom with rainbow shelves, soft rugs, and bright windows",
            color_harmony="Warm pastel rainbow palette, soft cream and sky blue lighting",
            art_style=STYLE_SUFFIX,
            fallback_subjects=[
                (
                    'five cute anthropomorphic smiling letter characters standing side by side in a straight line from left to right. '
                    'On the far left, a pink letter "A" holding a flute. Next to it, a yellow letter "E" playing an acoustic guitar. '
                    'In the center, a blue letter "I" playing a colorful xylophone. Next to it, an orange letter "O" blowing a golden trumpet. '
                    'On the far right, a green letter "U" playing a small drum'
                ),
                (
                    'five cute anthropomorphic smiling letters "A", "E", "I", "O", and "U" gathered cheerfully around colorful open picture books '
                    'with floating golden stars and musical notes'
                ),
                (
                    'five cute anthropomorphic smiling letters — pink "A", yellow "E", blue "I", orange "O", and green "U" — '
                    'dancing happily together with floating confetti and sparkles'
                ),
            ],
            base_seed=base_seed,
            character_notes=(
                'Consistent vowel cast: pink letter "A", yellow letter "E", blue letter "I", '
                'orange letter "O", and green letter "U". ' + LETTER_CHARACTER_STYLE
            ),
        )
    elif any(k in combined for k in ("granja", "vaca", "pato", "pollito", "gallina", "oveja", "cerdito")):
        bible = SongVisualBible(
            theme_name="Granja Alegre",
            world_setting="in a sunny whimsical storybook farm with green hills, a wooden fence, and a cozy red barn",
            color_harmony="Sunny warm yellow, fresh meadow green, and soft sky blue lighting",
            art_style=STYLE_SUFFIX,
            fallback_subjects=[
                "cute friendly farm animals standing side by side singing and dancing together in a sunny pasture",
                "happy baby farm animals playing together by a cozy red barn under a pastel rainbow",
            ],
            base_seed=base_seed,
            character_notes="Each cute cartoon animal has big expressive kawaii eyes, rosy cheeks, and a happy smiling face.",
        )
    elif any(k in combined for k in ("dormir", "luna", "estrella", "sueño", "cuna", "noche")):
        bible = SongVisualBible(
            theme_name="Dulces Sueños",
            world_setting="in a dreamy cozy pastel night sky with soft fluffy clouds and glowing moonbeams",
            color_harmony="Soft lavender, warm golden starlight, and gentle midnight pastel blue lighting",
            art_style=STYLE_SUFFIX,
            fallback_subjects=[
                "a cute sleepy glowing crescent moon and twinkling smiling stars floating over fluffy pastel clouds",
                "cozy peaceful woodland animal friends resting happily on soft clouds under glowing stars",
            ],
            base_seed=base_seed,
            character_notes="Each dreamy character has soft rounded kawaii shapes, gentle closed or sparkling eyes, and a peaceful smile.",
        )
    elif any(k in combined for k in ("mar", "pez", "peces", "barco", "océano", "ballena")):
        bible = SongVisualBible(
            theme_name="Fondo del Mar",
            world_setting="in a bright crystal-clear turquoise underwater coral kingdom with gentle sunbeams and floating bubbles",
            color_harmony="Bright turquoise, coral pink, and sunny aqua pastel lighting",
            art_style=STYLE_SUFFIX,
            fallback_subjects=[
                "cute colorful smiling fish and sea friends swimming side by side among sparkling bubbles",
                "playful cartoon ocean creatures dancing happily near pastel coral reefs",
            ],
            base_seed=base_seed,
            character_notes="Each cute sea creature has big glossy kawaii eyes, rosy cheeks, and a cheerful smiling expression.",
        )
    elif any(k in combined for k in ("número", "numeros", "contar", "uno, dos, tres")):
        bible = SongVisualBible(
            theme_name="Aventura de Números",
            world_setting="in a sunny playful park with colorful floating balloons, soft grass, and rolling green hills",
            color_harmony="Bright cheerful pastel primary palette, soft cream and sunny daylight",
            art_style=STYLE_SUFFIX,
            fallback_subjects=[
                'cute anthropomorphic smiling number characters "1", "2", and "3" standing side by side holding colorful pastel balloons and musical notes',
                'cheerful cute anthropomorphic numbers celebrating with floating stars, ribbons, and pastel balloons',
            ],
            base_seed=base_seed,
            character_notes="Each bold 3D-like number character has big cute eyes, a happy smiling face, tiny arms, and tiny legs.",
        )
    else:
        bible = SongVisualBible(
            theme_name="Mundo de Cuento Infantil",
            world_setting="in a bright sunny storybook meadow with cozy cottages, rainbow flowers, and fluffy clouds",
            color_harmony="Warm pastel storybook palette, soft cream and golden daylight",
            art_style=STYLE_SUFFIX,
            fallback_subjects=FALLBACK_SCENES,
            base_seed=base_seed,
            character_notes="Each cute kawaii character has big expressive eyes, a happy smiling face, and soft rounded shapes.",
        )

    logger.info("Análisis de canción completado -> Tema: '%s'", bible.theme_name)
    return bible


def align_scene_text(
    whisper_text: str,
    reference_lines: list[str],
    scene_start: float,
    total_duration: float,
) -> str:
    """
    Si existe letra de referencia en ./letras/, busca la línea que mejor coincide
    con el texto de Whisper (y su posición temporal) para evitar errores de transcripción.
    """
    if not reference_lines:
        return whisper_text

    w_tokens = set(re.findall(r"[a-záéíóúüñ0-9]+", whisper_text.lower()))
    if not w_tokens:
        approx_idx = min(
            len(reference_lines) - 1,
            max(0, int((scene_start / max(total_duration, 1.0)) * len(reference_lines))),
        )
        return reference_lines[approx_idx]

    best_line = whisper_text
    best_score = 0.0
    approx_pos = scene_start / max(total_duration, 1.0)
    n_lines = len(reference_lines)

    for idx, ref_line in enumerate(reference_lines):
        r_tokens = set(re.findall(r"[a-záéíóúüñ0-9]+", ref_line.lower()))
        if not r_tokens:
            continue
        overlap = len(w_tokens & r_tokens) / max(1, min(len(w_tokens), len(r_tokens)))
        # Pequeña bonificación por cercanía temporal en la canción
        line_pos = idx / max(1, n_lines - 1)
        pos_bonus = max(0.0, 0.20 - abs(approx_pos - line_pos))
        score = overlap + pos_bonus
        if overlap >= 0.25 and score > best_score:
            best_score = score
            best_line = ref_line

    return best_line


def spanish_lyrics_to_english_prompt(
    text: str,
    bible: SongVisualBible,
    scene_index: int,
) -> str:
    """
    Construye un prompt visual rico en inglés para FLUX.2 siguiendo la estructura:
    estilo + encuadre -> sujetos y composición espacial + escenario ->
    detalles consistentes de personajes -> paleta, iluminación y acabado.
    """
    lowered = text.lower()
    matched_visuals: list[str] = []
    seen: set[str] = set()

    # 1. Coincidencia principal por frase / contexto completo (composición espacial rica)
    for pattern, visual in PHRASE_TO_ENGLISH_VISUALS:
        if re.search(pattern, lowered):
            seen.add(visual)
            matched_visuals.append(visual)
            break

    # 2. Completar con hasta 1 elemento adicional si no hubo coincidencia rica de frase
    if not matched_visuals:
        words = re.findall(r"[a-záéíóúüñ]+", lowered)
        for w in words:
            if len(matched_visuals) >= 2:
                break
            visual = SPANISH_TO_ENGLISH_VISUALS.get(w)
            if visual and visual not in seen:
                seen.add(visual)
                matched_visuals.append(visual)

    if matched_visuals:
        subject = ", alongside ".join(matched_visuals) if len(matched_visuals) > 1 else matched_visuals[0]
    else:
        subject = bible.fallback_subjects[scene_index % len(bible.fallback_subjects)]

    # Insertar el escenario tras la primera oración si el sujeto tiene varias oraciones
    if ". " in subject:
        first_sentence, rest = subject.split(". ", 1)
        scene_body = f"{first_sentence.rstrip('.')} {bible.world_setting}. {rest.rstrip('.')}."
    else:
        scene_body = f"{subject.rstrip('.')} {bible.world_setting}."

    character_detail = (
        LETTER_CHARACTER_STYLE
        if ('letter "' in scene_body or 'letters "' in scene_body)
        else re.sub(r"^Consistent [^.]+\.\s*", "", bible.character_notes)
    )
    parts = [f"{STYLE_PREFIX}, {scene_body}"]
    if character_detail:
        parts.append(character_detail.rstrip(".") + ".")
    parts.append(f"{bible.color_harmony}, {bible.art_style}.")
    return " ".join(parts)


def _split_long_span(
    start: float,
    end: float,
    text: str,
    target_dur: float = 7.0,
    max_dur: float = 8.0,
) -> list[tuple[float, float, str]]:
    """Divide un intervalo largo (> max_dur) en sub-intervalos de ~6-8 segundos."""
    span = end - start
    if span <= max_dur:
        return [(start, end, text)]
    count = max(2, int(round(span / target_dur)))
    step = span / count
    return [(start + i * step, start + (i + 1) * step, text) for i in range(count)]


def build_scenes(
    segments: list[Segment],
    total_duration: float,
    bible: SongVisualBible,
    reference_lines: list[str] | None = None,
    min_dur: float = 6.0,
    max_dur: float = 8.0,
) -> list[Scene]:
    """
    Agrupa segmentos para obtener una imagen cada 6-8 segundos cubriendo de forma
    continua todo el rango [0.0, total_duration], alineando cada escena con la
    letra de referencia (si existe) y el universo visual de la canción.
    """
    raw_groups: list[tuple[float, float, str]] = []

    if not segments:
        raw_groups = _split_long_span(0.0, total_duration, "", target_dur=7.0, max_dur=max_dur)
    else:
        cur_start = 0.0
        cur_texts: list[str] = []

        for idx, seg in enumerate(segments):
            if idx == 0 and seg.start > max_dur:
                raw_groups.extend(_split_long_span(0.0, seg.start, "", target_dur=7.0, max_dur=max_dur))
                cur_start = seg.start

            cur_texts.append(seg.text)
            elapsed = seg.end - cur_start

            is_last = idx == len(segments) - 1
            if elapsed >= min_dur or is_last:
                end_time = total_duration if is_last else seg.end
                combined_text = " ".join(cur_texts).strip()
                raw_groups.extend(
                    _split_long_span(cur_start, end_time, combined_text, target_dur=7.0, max_dur=max_dur)
                )
                cur_start = end_time
                cur_texts = []

    merged: list[tuple[float, float, str]] = []
    for start, end, text in raw_groups:
        if merged and (end - start) < 3.0:
            prev_s, _, prev_t = merged[-1]
            merged[-1] = (prev_s, end, f"{prev_t} {text}".strip())
        else:
            merged.append((start, end, text))

    scenes: list[Scene] = []
    ref_lines = reference_lines or []
    for i, (start, end, text) in enumerate(merged):
        aligned_text = align_scene_text(text, ref_lines, start, total_duration)
        prompt = spanish_lyrics_to_english_prompt(aligned_text, bible, i)
        scenes.append(Scene(index=i, start=start, end=end, text=aligned_text, prompt=prompt))

    return scenes


def create_pastel_fallback_image(dest_path: Path, scene_index: int) -> Path:
    """Genera una imagen pastel degradada 1280x720 con Pillow como fallback."""
    width, height = 1280, 720
    c1, c2 = PASTEL_PALETTES[scene_index % len(PASTEL_PALETTES)]
    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        ratio = y / max(1, height - 1)
        r = int(c1[0] * (1 - ratio) + c2[0] * ratio)
        g = int(c1[1] * (1 - ratio) + c2[1] * ratio)
        b = int(c1[2] * (1 - ratio) + c2[2] * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))
    img.save(dest_path, format="PNG")
    return dest_path


def liberar_memoria_mps() -> None:
    """
    Libera referencias de Python y vacía la caché de MPS.
    Ejecuta SIEMPRE gc.collect() antes de torch.mps.empty_cache().
    """
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _format_memory_status() -> str:
    """Devuelve un resumen ligero del estado de memoria (MPS y pico RSS del proceso)."""
    parts: list[str] = []
    if torch.backends.mps.is_available():
        curr_fn = getattr(torch.mps, "current_allocated_memory", None)
        drv_fn = getattr(torch.mps, "driver_allocated_memory", None)
        max_fn = getattr(torch.mps, "recommended_max_memory", None)
        try:
            if callable(curr_fn):
                parts.append(f"MPS alloc={curr_fn() / (1024 ** 3):.2f} GB")
            if callable(drv_fn):
                parts.append(f"MPS driver={drv_fn() / (1024 ** 3):.2f} GB")
            if callable(max_fn):
                parts.append(f"MPS rec_max={max_fn() / (1024 ** 3):.2f} GB")
        except Exception:  # noqa: BLE001
            pass

    try:
        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # En macOS ru_maxrss viene en bytes; en Linux en KiB.
        peak_gb = (
            ru_maxrss / (1024 ** 3)
            if sys.platform == "darwin"
            else ru_maxrss / (1024 ** 2)
        )
        parts.append(f"RSS pico={peak_gb:.2f} GB")
    except Exception:  # noqa: BLE001
        pass

    return " | ".join(parts) if parts else "memoria N/D"


def is_flux_model(model_id: str) -> bool:
    """Indica si el model_id corresponde a la familia FLUX.2 [Klein]."""
    lowered = model_id.lower()
    return "flux" in lowered or "klein" in lowered


def load_image_pipeline(
    model_id: str = DEFAULT_IMAGE_MODEL,
    enable_attention_slicing: bool = False,
) -> Flux2KleinPipeline | StableDiffusionPipeline:
    """
    Carga el generador local optimizado para Apple Silicon M1 (MPS).
    Por defecto usa FLUX.2 [Klein] 4B (bfloat16 en MPS/CUDA, float32 en CPU).
    Mantiene compatibilidad si se pasa explícitamente un modelo Stable Diffusion.
    """
    use_mps = torch.backends.mps.is_available()
    use_cuda = torch.cuda.is_available()
    device = "mps" if use_mps else ("cuda" if use_cuda else "cpu")

    if is_flux_model(model_id):
        # Mantener bfloat16 en MPS/CUDA (no cambiar dtype en esta prueba).
        # Siguiente prueba opcional si el Monitor de Actividad muestra swap:
        #   - evaluar cambio de dtype (p. ej. bandera/config) si aplica, y/o
        #   - sustituir `pipe.to(device)` por `pipe.enable_model_cpu_offload()`.
        dtype = torch.bfloat16 if (use_mps or use_cuda) else torch.float32
        logger.info("Cargando FLUX.2 [Klein] '%s' en %s (%s)...", model_id, device, dtype)
        pipe = Flux2KleinPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
        )
        pipe = pipe.to(device)

        # Flux2KleinPipeline no expone enable_vae_slicing/tiling en la raíz:
        # activarlos directamente sobre pipe.vae con comprobación defensiva.
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            if hasattr(vae, "enable_slicing"):
                vae.enable_slicing()
                logger.info("VAE slicing activado en pipe.vae.")
            if hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
                logger.info("VAE tiling activado en pipe.vae.")

        # Priorizamos VAE slicing/tiling; attention slicing queda como opción
        # configurable (desactivada por defecto por posible impacto en latencia).
        if enable_attention_slicing and hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing("auto")
            logger.info("Attention slicing ('auto') activado en pipe.")

        return pipe

    dtype = torch.float16 if (use_mps or use_cuda) else torch.float32
    logger.info("Cargando Stable Diffusion local '%s' en %s (%s)...", model_id, device, dtype)
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        algorithm_type="dpmsolver++",
        final_sigmas_type="sigma_min",
        use_karras_sigmas=True,
    )
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    return pipe


def _prepare_cover_scene_image(cover_path: Path, dest_path: Path) -> Path:
    """
    Normaliza la imagen de portada (orientación EXIF + RGB PNG) para usarla
    directamente como primera escena del video en FFmpeg.
    """
    with Image.open(cover_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        img.save(dest_path, format="PNG")
    logger.info(
        "Escena 01 usa portada original '%s' (%dx%d).",
        cover_path.name,
        img.width,
        img.height,
    )
    return dest_path


def _load_reference_cover_image(
    cover_path: Path,
    max_area: int = DEFAULT_REFERENCE_MAX_AREA,
) -> Image.Image:
    """
    Carga la imagen de portada en RGB como referencia visual (colores, estilo y personajes)
    para FLUX.2 [Klein] 4B, ajustando el tamaño máximo para proteger la memoria en MPS.
    """
    with Image.open(cover_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")

    w, h = img.size
    if w * h > max_area:
        scale = (max_area / (w * h)) ** 0.5
        w = max(256, int(w * scale))
        h = max(256, int(h * scale))
    # Múltiplos de 16 para el encoder VAE de FLUX.2
    w = max(256, (w // 16) * 16)
    h = max(256, (h // 16) * 16)
    if (w, h) != img.size:
        img = img.resize((w, h), Image.Resampling.LANCZOS)
    logger.info(
        "Portada '%s' cargada como plantilla visual para FLUX.2 (%dx%d).",
        cover_path.name,
        img.width,
        img.height,
    )
    return img


def generate_scene_image(
    pipe: Flux2KleinPipeline | StableDiffusionPipeline,
    prompt: str,
    dest_path: Path,
    scene_index: int,
    base_seed: int = 1000,
    steps: int = DEFAULT_INFERENCE_STEPS,
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    width: int = DEFAULT_IMAGE_WIDTH,
    height: int = DEFAULT_IMAGE_HEIGHT,
    reference_image: Image.Image | None = None,
) -> Path:
    """
    Genera una ilustración 16:9 (default 1024x576 -> escalada a 1080p en FFmpeg)
    usando FLUX.2 [Klein] 4B (o Stable Diffusion si se especificó uno).
    Si se proporciona reference_image (portada) y el modelo es FLUX.2, la pasa
    como imagen de referencia para preservar paleta, estilo y personajes.
    Usa fallback pastel único si falla.
    """
    t0 = time.perf_counter()
    result = None
    image = None
    try:
        # Asegurar múltiplos de 16 para FLUX.2 / SD
        safe_width = max(256, (width // 16) * 16)
        safe_height = max(256, (height // 16) * 16)
        generator = torch.Generator("cpu").manual_seed(base_seed + scene_index * 17)

        if isinstance(pipe, Flux2KleinPipeline):
            flux_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "width": safe_width,
                "height": safe_height,
                "num_inference_steps": steps,
                "guidance_scale": guidance_scale,
                "max_sequence_length": 512,
                "generator": generator,
            }
            if reference_image is not None:
                flux_kwargs["image"] = reference_image
            result = pipe(**flux_kwargs)
        else:
            result = pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                width=safe_width,
                height=safe_height,
                num_inference_steps=steps,
                guidance_scale=guidance_scale if guidance_scale > 1.0 else 7.5,
                generator=generator,
            )

        image = result.images[0].convert("RGB")
        image.save(dest_path, format="PNG")
        if torch.backends.mps.is_available() and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t0
        mem_status = _format_memory_status()
        logger.info(
            "Escena %02d generada localmente (%dx%d) en %.2fs | %s",
            scene_index + 1,
            safe_width,
            safe_height,
            elapsed,
            mem_status,
        )
        return dest_path
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - t0
        logger.warning(
            "Fallo generando escena %02d tras %.2fs (%s); usando fallback pastel. | %s",
            scene_index + 1,
            elapsed,
            exc,
            _format_memory_status(),
        )
        return create_pastel_fallback_image(dest_path, scene_index)
    finally:
        del result
        del image
        liberar_memoria_mps()


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escapa una ruta para usarla dentro de un filtro libass en filter_complex."""
    s = str(path.resolve())
    s = s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return s


def _camera_zoompan_expr(scene_index: int, frames: int) -> tuple[str, str, str]:
    """
    Alterna 4 movimientos de cámara cinematográficos para evitar monotonía:
    0: Zoom-in suave
    1: Paneo izquierda -> derecha (con ligero zoom 1.12x)
    2: Zoom-out suave
    3: Paneo derecha -> izquierda (con ligero zoom 1.12x)
    """
    denom = max(1, frames - 1)
    mode = scene_index % 4
    if mode == 0:
        z = f"1.0+0.14*on/{denom}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif mode == 1:
        z = "1.12"
        x = f"(iw-iw/zoom)*on/{denom}"
        y = "ih/2-(ih/zoom/2)"
    elif mode == 2:
        z = f"1.14-0.14*on/{denom}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    else:
        z = "1.12"
        x = f"(iw-iw/zoom)*(1-on/{denom})"
        y = "ih/2-(ih/zoom/2)"
    return z, x, y


def burn_subtitles_on_video(
    clean_video_path: Path,
    ass_path: Path,
    output_path: Path,
    ffmpeg_exe: str,
) -> None:
    """
    Quema un archivo de subtítulos .ass sobre un video limpio (_clean.mp4)
    copiando el audio sin recodificarlo. Tarda solo unos segundos.
    """
    if not clean_video_path.exists():
        raise FileNotFoundError(f"No existe el video limpio: {clean_video_path}")
    if not ass_path.exists():
        raise FileNotFoundError(f"No existe el archivo de subtítulos: {ass_path}")

    escaped_ass = escape_ffmpeg_filter_path(ass_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(clean_video_path),
        "-vf",
        f"ass='{escaped_ass}'",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    logger.info("Quemando subtítulos '%s' -> '%s'...", ass_path.name, output_path.name)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg falló al quemar subtítulos (código {proc.returncode}):\n{proc.stderr[-1000:]}")


def assemble_video(
    scenes: list[Scene],
    ass_path: Path,
    audio_path: Path,
    output_path: Path,
    ffmpeg_exe: str,
    clean_output_path: Path | None = None,
    fps: int = 30,
    fade_duration: float = 0.75,
) -> Path:
    """
    Ensambla el video 1080p en dos pasos:
    1. Genera el video limpio (_clean.mp4) con movimientos de cámara, xfade,
       realce de color, fade-in/out y audio normalizado (-14 LUFS).
    2. Quema los subtítulos karaoke .ass sobre el video limpio para producir
       el .mp4 final, permitiendo editar/re-quemar subtítulos luego en segundos.
    """
    if not scenes:
        raise ValueError("No hay escenas para ensamblar.")

    if clean_output_path is None:
        clean_output_path = output_path.with_name(f"{output_path.stem}_clean{output_path.suffix}")

    n = len(scenes)
    min_scene_dur = min(s.duration for s in scenes)
    eff_fade = min(fade_duration, max(0.2, min_scene_dur * 0.35)) if n > 1 else 0.0
    total_duration = sum(s.duration for s in scenes)

    cmd: list[str] = [ffmpeg_exe, "-y"]
    filter_parts: list[str] = []

    for i, scene in enumerate(scenes):
        if scene.image_path is None or not scene.image_path.exists():
            raise FileNotFoundError(f"Falta imagen para la escena {i}")

        clip_dur = scene.duration + (eff_fade if i < n - 1 else 0.0)
        frames = max(2, int(round(clip_dur * fps)))

        cmd.extend(["-i", str(scene.image_path)])
        z_expr, x_expr, y_expr = _camera_zoompan_expr(i, frames)

        # Escalar a 2560x1440 antes de zoompan elimina el jitter en 1080p
        filter_parts.append(
            f"[{i}:v]"
            f"scale=2560:1440:force_original_aspect_ratio=increase,"
            f"crop=2560:1440,setsar=1,"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':"
            f"d={frames}:s=1920x1080:fps={fps},"
            f"format=yuv420p,setpts=PTS-STARTPTS[v{i}]"
        )

    audio_input_idx = n
    cmd.extend(["-i", str(audio_path)])

    if n == 1:
        current_label = "[v0]"
    else:
        cumulative_offset = 0.0
        current_label = "[v0]"
        for i in range(1, n):
            cumulative_offset += scenes[i - 1].duration
            transition = XFADE_TRANSITIONS[(i - 1) % len(XFADE_TRANSITIONS)]
            out_label = f"[xf{i}]"
            filter_parts.append(
                f"{current_label}[v{i}]xfade=transition={transition}:"
                f"duration={eff_fade:.3f}:offset={cumulative_offset:.3f}{out_label}"
            )
            current_label = out_label

    # Realce de color pastel y fade-in/out suaves (sin subtítulos para guardar copia limpia)
    fade_out_start = max(0.0, total_duration - 0.8)
    filter_parts.append(
        f"{current_label}eq=saturation=1.10:contrast=1.03,"
        f"fade=t=in:st=0:d=0.6,"
        f"fade=t=out:st={fade_out_start:.3f}:d=0.8[vout]"
    )

    # Normalización de audio estándar YouTube (-14 LUFS)
    filter_parts.append(f"[{audio_input_idx}:a]loudnorm=I=-14:TP=-1.5:LRA=11[aout]")

    clean_output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend([
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(clean_output_path),
    ])

    logger.info("Ejecutando FFmpeg para generar video limpio '%s'...", clean_output_path.name)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg falló (código {proc.returncode}):\n{proc.stderr[-1000:]}")

    burn_subtitles_on_video(
        clean_video_path=clean_output_path,
        ass_path=ass_path,
        output_path=output_path,
        ffmpeg_exe=ffmpeg_exe,
    )
    return clean_output_path


def cleanup_temp(temp_dir: Path) -> None:
    """Elimina los archivos temporales dentro de ./temp/ sin borrar la carpeta."""
    if not temp_dir.exists():
        return
    for item in temp_dir.iterdir():
        try:
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
        except OSError as exc:
            logger.warning("No se pudo eliminar temporal %s: %s", item, exc)


def refine_scene_prompts_with_llm(
    scenes: list[Scene],
    bible: SongVisualBible,
    model_id: str = DEFAULT_PROMPT_LLM,
    has_reference_image: bool = False,
) -> None:
    """
    Usa un LLM local ligero (Qwen2.5-1.5B-Instruct) para redactar prompts
    ricos en lenguaje natural para FLUX.2 [Klein] 4B (80-140 palabras) con
    composición espacial clara, letras/números antropomórficos cuando aplica,
    sin humanos/niños y con estilo uniforme de cuento infantil kawaii.
    """
    if not scenes:
        return

    use_mps = torch.backends.mps.is_available()
    device = "mps" if use_mps else "cpu"
    dtype = torch.float16 if use_mps else torch.float32

    logger.info("Cargando LLM local '%s' en %s para refinar prompts FLUX.2...", model_id, device)
    tokenizer = None
    model = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
        model.eval()

        reference_guidance = (
            "- A cover reference image will be provided to FLUX.2 alongside your prompt. "
            "Explicitly instruct FLUX.2 at the beginning to keep the exact same illustration style, "
            "color palette, and character designs from the reference image while creating a brand-new scene "
            "with new poses, actions, and camera framing matching the Spanish verse.\n"
            if has_reference_image
            else ""
        )

        system_msg = (
            "You are an expert children's storybook art director writing image prompts for FLUX.2 [Klein] 4B. "
            "Given a Spanish song lyric verse and the song's visual bible, write ONE rich, vivid English image prompt "
            "of 75 to 135 words in natural, descriptive sentences.\n"
            "Follow this exact 5-part structure:\n"
            "1. Opener: Start with '2D kawaii storybook illustration, wide shot,' (or 'medium wide shot,').\n"
            "2. Main Subject & Setting: Describe the characters, their clear spatial arrangement (e.g., on the far left, in the center, on the right, side by side), and the background setting.\n"
            "3. Specific Details & Actions: Describe each character's color, pose, props, or action faithfully matching the Spanish verse. "
            "Whenever the verse mentions letters (A, E, I, O, U) or numbers, make those exact quoted letters/numbers the cute anthropomorphic main characters (e.g., pink letter \"A\", yellow letter \"E\", blue letter \"I\", orange letter \"O\", green letter \"U\").\n"
            "4. Character Appearance: Add a short sentence describing their shared kawaii design (e.g., 'Each bold 3D-like letter has big cute eyes, a happy smiling face, tiny arms, and tiny legs.').\n"
            "5. Closer: End with the color palette, lighting, and 'crisp clean lines, whimsical children's book art style.'\n"
            "Strict rules:\n"
            f"{reference_guidance}"
            "- Output ONLY the final English prompt paragraph. No quotes around the whole prompt, no preamble, no bullet points.\n"
            "- NEVER include humans, children, kids, boys, girls, or people.\n"
            "- NEVER write negative instructions like 'no text' or 'no humans'.\n"
            "Gold-standard example:\n"
            "2D kawaii storybook illustration, wide shot, five cute anthropomorphic smiling letter characters standing side by side in a straight line from left to right inside a sunny magical preschool playroom with rainbow shelves, soft rugs, and bright windows. "
            "On the far left, a pink letter \"A\" holding a flute. Next to it, a yellow letter \"E\" playing an acoustic guitar. "
            "In the center, a blue letter \"I\" playing a colorful xylophone. Next to it, an orange letter \"O\" blowing a golden trumpet. "
            "On the far right, a green letter \"U\" playing a small drum. "
            "Each bold 3D-like letter has big cute eyes, a happy smiling face, tiny arms, and tiny legs. "
            "Warm pastel rainbow palette, soft cream and sky blue lighting, crisp clean lines, whimsical children's book art style."
        )

        for scene in scenes:
            verse = scene.text.strip() or "(instrumental cheerful music break)"
            user_msg = (
                f"Song theme: {bible.theme_name}\n"
                f"Setting: {bible.world_setting}\n"
                f"Character consistency notes: {bible.character_notes}\n"
                f"Palette & lighting: {bible.color_harmony}\n"
                f"Spanish verse for this scene: {verse}\n"
                f"Reference draft: {scene.prompt}\n"
                "Write the final English FLUX.2 prompt:"
            )
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]
            chat_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer([chat_text], return_tensors="pt").to(device)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=220,
                    do_sample=True,
                    temperature=0.55,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = output_ids[0][inputs.input_ids.shape[1]:]
            prompt_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            prompt_text = re.sub(r"\s+", " ", prompt_text).strip()
            # Quitar comillas envolventes solo si envuelven todo el párrafo
            if len(prompt_text) >= 2 and prompt_text[0] == prompt_text[-1] and prompt_text[0] in ('"', "'"):
                prompt_text = prompt_text[1:-1].strip()
            # Quitar instrucciones negativas accidentales
            prompt_text = re.sub(r",?\s*\bno (text|humans|people|children)\b", "", prompt_text, flags=re.IGNORECASE).strip()

            words = prompt_text.split()
            if len(words) >= 20:
                if len(words) > 165:
                    prompt_text = " ".join(words[:165]).rstrip(",;") + "."
                if "whimsical children's book art style" not in prompt_text.lower():
                    prompt_text = prompt_text.rstrip(".") + f". {bible.color_harmony}, {bible.art_style}."
                scene.prompt = prompt_text
    except Exception as exc:  # noqa: BLE001
        logger.warning("No se pudo refinar prompts con LLM (%s); usando prompts base.", exc)
    finally:
        del model
        del tokenizer
        liberar_memoria_mps()


@dataclass
class PreparedSong:
    song: SongPackage
    ass_path: Path
    output_path: Path
    clean_output_path: Path
    bible: SongVisualBible
    scenes: list[Scene]
    segments: list[Segment]
    duration: float


def prepare_song_storyboard(
    song: SongPackage,
    output_dir: Path,
    temp_dir: Path,
    ffmpeg_exe: str,
    whisper_model: whisper.Whisper,
    prompt_llm: str | None = DEFAULT_PROMPT_LLM,
) -> PreparedSong:
    """
    Etapa 1: Transcribe con Whisper, genera subtítulos .ass (alineados con el .srt
    de la carpeta de la canción si existe, y máximo 2 líneas por pantalla), analiza
    el tema de la canción, construye las escenas (6-8s) y refina los prompts con LLM local.
    Se ejecuta antes de cargar FLUX.2 para no compartir memoria unificada en Macs de 16GB.
    """
    temp_dir.mkdir(parents=True, exist_ok=True)
    song_name = song.name
    song_output_dir = output_dir / song_name
    song_output_dir.mkdir(parents=True, exist_ok=True)

    ass_path = song_output_dir / f"{song_name}.ass"
    output_path = song_output_dir / f"{song_name}.mp4"
    clean_output_path = song_output_dir / f"{song_name}_clean.mp4"

    reference_lines = load_reference_lyrics(song.srt_path)
    timed_srt_segments = load_timed_srt_segments(song.srt_path)
    if timed_srt_segments:
        _, duration = decode_audio_16k(song.audio_path, ffmpeg_exe)
        segments = timed_srt_segments
        subtitle_chunks = generate_ass_subtitles(
            segments,
            ass_path,
            song_title=song_name,
            duration=duration,
            preserve_segments=True,
        )
    else:
        initial_prompt = " ".join(reference_lines) if reference_lines else None
        segments, duration = transcribe_audio(
            song.audio_path,
            ffmpeg_exe,
            whisper_model,
            language="es",
            initial_prompt=initial_prompt,
        )
        subtitle_chunks = generate_ass_subtitles(
            segments,
            ass_path,
            song_title=song_name,
            duration=duration,
            reference_lines=reference_lines,
        )

    full_lyrics_text = (
        "\n".join(reference_lines)
        if reference_lines
        else " ".join(seg.text for seg in segments)
    )
    bible = analyze_song_theme(song_name, full_lyrics_text)

    scenes = build_scenes(
        segments,
        duration,
        bible=bible,
        reference_lines=reference_lines,
    )
    has_cover = song.cover_path is not None and song.cover_path.is_file()
    scenes_to_refine = scenes[1:] if has_cover else scenes
    if has_cover:
        for sc in scenes_to_refine:
            sc.prompt = (
                "Using the exact same illustration style, color palette, and character designs "
                f"from the reference image, depict a new scene: {sc.prompt}"
            )
    if prompt_llm and scenes_to_refine:
        refine_scene_prompts_with_llm(
            scenes_to_refine,
            bible,
            model_id=prompt_llm,
            has_reference_image=has_cover,
        )

    return PreparedSong(
        song=song,
        ass_path=ass_path,
        output_path=output_path,
        clean_output_path=clean_output_path,
        bible=bible,
        scenes=scenes,
        segments=subtitle_chunks,
        duration=duration,
    )


def render_prepared_song(
    prepared: PreparedSong,
    temp_dir: Path,
    ffmpeg_exe: str,
    image_pipe: Flux2KleinPipeline | StableDiffusionPipeline,
    inference_steps: int = DEFAULT_INFERENCE_STEPS,
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    width: int = DEFAULT_IMAGE_WIDTH,
    height: int = DEFAULT_IMAGE_HEIGHT,
) -> dict[str, Any]:
    """
    Etapa 2: Genera las ilustraciones de cada escena con FLUX.2 y ensambla el MP4.
    Si la carpeta de la canción incluye portada, la usa como escena 01 y como imagen
    de referencia (estilo, colores y personajes) para las escenas restantes en FLUX.2.
    """
    song = prepared.song
    song_name = song.name
    has_cover = song.cover_path is not None and song.cover_path.is_file()
    reference_image: Image.Image | None = None

    if has_cover and song.cover_path is not None:
        if isinstance(image_pipe, Flux2KleinPipeline):
            reference_image = _load_reference_cover_image(song.cover_path)
        else:
            logger.info(
                "Portada '%s' se usará como escena 01 (referencia visual en generación solo aplica a FLUX.2).",
                song.cover_path.name,
            )

    logger.info("Generando %d escenas visuales para '%s'...", len(prepared.scenes), song_name)

    scenes_t0 = time.perf_counter()
    generated_count = 0
    try:
        for scene in prepared.scenes:
            img_path = temp_dir / f"{song_name}_scene_{scene.index:03d}.png"
            if has_cover and song.cover_path is not None and scene.index == 0:
                logger.info("Escena %02d | Portada: %s", scene.index + 1, song.cover_path.name)
                scene.image_path = _prepare_cover_scene_image(song.cover_path, img_path)
                continue

            logger.info("Escena %02d | Letra: %s", scene.index + 1, scene.text[:80] or "(instrumental)")
            logger.info("Escena %02d | Prompt: %s", scene.index + 1, scene.prompt)
            scene.image_path = generate_scene_image(
                pipe=image_pipe,
                prompt=scene.prompt,
                dest_path=img_path,
                scene_index=scene.index,
                base_seed=prepared.bible.base_seed,
                steps=inference_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                reference_image=reference_image,
            )
            generated_count += 1
    finally:
        if reference_image is not None:
            reference_image.close()
            del reference_image

    scenes_elapsed = time.perf_counter() - scenes_t0
    if generated_count > 0:
        logger.info(
            "Resumen escenas '%s': %d generadas%s en %.2fs (promedio %.2fs/escena) | %s",
            song_name,
            generated_count,
            " (+1 portada)" if has_cover else "",
            scenes_elapsed,
            scenes_elapsed / generated_count,
            _format_memory_status(),
        )

    liberar_memoria_mps()

    clean_path = assemble_video(
        scenes=prepared.scenes,
        ass_path=prepared.ass_path,
        audio_path=song.audio_path,
        output_path=prepared.output_path,
        clean_output_path=prepared.clean_output_path,
        ffmpeg_exe=ffmpeg_exe,
    )

    result_meta: dict[str, Any] = {
        "status": "completado",
        "folder": str(song.folder_path),
        "audio": str(song.audio_path),
        "output": str(prepared.output_path),
        "clean_output": str(clean_path),
        "subtitles": str(prepared.ass_path),
        "theme": prepared.bible.theme_name,
        "duration_sec": round(prepared.duration, 2),
        "scenes_count": len(prepared.scenes),
        "segments_count": len(prepared.segments),
        "processed_at": datetime.now(timezone.utc).isoformat(),
    }
    if song.cover_path is not None:
        result_meta["cover"] = str(song.cover_path)
    if song.srt_path is not None:
        result_meta["srt_source"] = str(song.srt_path)
    return result_meta


def process_song(
    song: SongPackage,
    output_dir: Path,
    temp_dir: Path,
    ffmpeg_exe: str,
    whisper_model: whisper.Whisper,
    image_pipe: Flux2KleinPipeline | StableDiffusionPipeline,
    sd_steps: int = DEFAULT_INFERENCE_STEPS,
    prompt_llm: str | None = DEFAULT_PROMPT_LLM,
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    width: int = DEFAULT_IMAGE_WIDTH,
    height: int = DEFAULT_IMAGE_HEIGHT,
) -> dict[str, Any]:
    """Ejecuta el pipeline completo para una canción y devuelve metadatos del resultado."""
    prepared = prepare_song_storyboard(
        song=song,
        output_dir=output_dir,
        temp_dir=temp_dir,
        ffmpeg_exe=ffmpeg_exe,
        whisper_model=whisper_model,
        prompt_llm=prompt_llm,
    )
    return render_prepared_song(
        prepared=prepared,
        temp_dir=temp_dir,
        ffmpeg_exe=ffmpeg_exe,
        image_pipe=image_pipe,
        inference_steps=sd_steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera videos musicales infantiles 1080p desde ./canciones/ usando FLUX.2 [Klein] 4B."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Número máximo de canciones a procesar por ejecución (default: 1).",
    )
    parser.add_argument(
        "--canciones-dir",
        type=Path,
        default=Path("./canciones"),
        help=(
            "Directorio con una subcarpeta por canción (nombre de carpeta = nombre de canción; "
            "adentro: .wav/.mp3, portada opcional y .srt opcional) (default: ./canciones)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./output"),
        help=(
            "Directorio raíz de salida; cada canción se guarda en "
            "--output-dir/<Nombre de la Canción>/ (default: ./output)."
        ),
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=Path("./temp"),
        help="Directorio temporal (default: ./temp).",
    )
    parser.add_argument(
        "--estado",
        type=Path,
        default=Path("./estado.json"),
        help="Archivo JSON de control de cola (default: ./estado.json).",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default="base",
        help="Modelo de openai-whisper a usar (default: base).",
    )
    parser.add_argument(
        "--image-model",
        "--sd-model",
        dest="image_model",
        type=str,
        default=DEFAULT_IMAGE_MODEL,
        help=f"Modelo local de generación de imágenes (default: {DEFAULT_IMAGE_MODEL}).",
    )
    parser.add_argument(
        "--steps",
        "--sd-steps",
        dest="steps",
        type=int,
        default=DEFAULT_INFERENCE_STEPS,
        help=f"Pasos de inferencia por imagen (default: {DEFAULT_INFERENCE_STEPS} para FLUX.2 Klein 4B).",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=DEFAULT_GUIDANCE_SCALE,
        help=f"Escala de guía para el generador de imágenes (default: {DEFAULT_GUIDANCE_SCALE}).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_IMAGE_WIDTH,
        help=f"Ancho de las imágenes generadas en px, múltiplo de 16 (default: {DEFAULT_IMAGE_WIDTH}).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_IMAGE_HEIGHT,
        help=f"Alto de las imágenes generadas en px, múltiplo de 16 (default: {DEFAULT_IMAGE_HEIGHT}).",
    )
    parser.add_argument(
        "--prompt-llm",
        type=str,
        default=DEFAULT_PROMPT_LLM,
        help=f"LLM local para mejorar prompts por escena (default: {DEFAULT_PROMPT_LLM}).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Desactiva el refinamiento de prompts con LLM local.",
    )
    parser.add_argument(
        "--attention-slicing",
        action="store_true",
        help=(
            "Activa pipe.enable_attention_slicing('auto') si está disponible "
            "(desactivado por defecto; prioriza VAE slicing/tiling para no penalizar latencia)."
        ),
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Reprocesa canciones aunque ya figuren como completadas en estado.json.",
    )
    parser.add_argument(
        "--rehacer-subtitulos",
        "--burn-subtitles",
        dest="rehacer_subtitulos",
        action="store_true",
        help=(
            "Modo rápido: vuelve a quemar los subtítulos .ass sobre los videos limpios "
            "(*_clean.mp4 dentro de --output-dir/<Canción>/) sin regenerar imágenes con FLUX."
        ),
    )
    parser.add_argument(
        "--regenerar-ass",
        action="store_true",
        help=(
            "Usado junto a --rehacer-subtitulos: vuelve a correr Whisper + alineación con "
            "el .srt de la carpeta de la canción para regenerar el archivo .ass antes de quemarlo."
        ),
    )
    parser.add_argument(
        "--cancion",
        type=str,
        default=None,
        help="Filtro opcional por nombre (subcadena) para procesar solo esa canción.",
    )
    return parser.parse_args(argv)


def run_reburn_subtitles(args: argparse.Namespace, ffmpeg_exe: str) -> int:
    """
    Re-quema subtítulos .ass sobre los videos limpios (*_clean.mp4) dentro de
    --output-dir/<Nombre de la Canción>/ (y también soporta *_clean.mp4 sueltos
    en la raíz de --output-dir por compatibilidad) en pocos segundos, sin volver
    a ejecutar FLUX ni el LLM.
    """
    clean_videos = sorted(
        set(args.output_dir.glob("*/*_clean.mp4")) | set(args.output_dir.glob("*_clean.mp4")),
        key=lambda p: str(p).lower(),
    )
    if args.cancion:
        needle = args.cancion.lower()
        clean_videos = [
            p
            for p in clean_videos
            if needle in p.name.lower() or needle in p.parent.name.lower()
        ]

    if not clean_videos:
        logger.error(
            "No se encontraron videos limpios (*_clean.mp4) en '%s'%s.",
            args.output_dir,
            f" que coincidan con '{args.cancion}'" if args.cancion else "",
        )
        return 1

    packages_by_name = {pkg.name: pkg for pkg in discover_song_packages(args.canciones_dir)}

    whisper_model: whisper.Whisper | None = None

    exit_code = 0
    try:
        for clean_path in clean_videos:
            song_name = clean_path.name[: -len("_clean.mp4")]
            song_output_dir = clean_path.parent
            ass_path = song_output_dir / f"{song_name}.ass"
            output_path = song_output_dir / f"{song_name}.mp4"

            try:
                if args.regenerar_ass or not ass_path.exists():
                    song = packages_by_name.get(song_name)
                    if song is None:
                        raise FileNotFoundError(
                            f"No se encontró la carpeta de la canción '{song_name}' en '{args.canciones_dir}'."
                        )
                    timed_srt_segments = load_timed_srt_segments(song.srt_path)
                    if timed_srt_segments:
                        _, duration = decode_audio_16k(song.audio_path, ffmpeg_exe)
                        generate_ass_subtitles(
                            timed_srt_segments,
                            ass_path,
                            song_title=song.name,
                            duration=duration,
                            preserve_segments=True,
                        )
                    else:
                        if whisper_model is None:
                            logger.info("Cargando modelo Whisper '%s' (cpu)...", args.whisper_model)
                            whisper_model = whisper.load_model(args.whisper_model, device="cpu")
                        reference_lines = load_reference_lyrics(song.srt_path)
                        initial_prompt = " ".join(reference_lines) if reference_lines else None
                        segments, duration = transcribe_audio(
                            song.audio_path,
                            ffmpeg_exe,
                            whisper_model,
                            language="es",
                            initial_prompt=initial_prompt,
                        )
                        generate_ass_subtitles(
                            segments,
                            ass_path,
                            song_title=song.name,
                            duration=duration,
                            reference_lines=reference_lines,
                        )

                burn_subtitles_on_video(
                    clean_video_path=clean_path,
                    ass_path=ass_path,
                    output_path=output_path,
                    ffmpeg_exe=ffmpeg_exe,
                )
                logger.info("=== Subtítulos actualizados: %s ===", output_path)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Error re-quemando subtítulos para '%s': %s", song_name, exc)
                exit_code = 1
    finally:
        if whisper_model is not None:
            del whisper_model
            liberar_memoria_mps()

    return exit_code


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    args = parse_args(argv)

    args.canciones_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.temp_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = get_ffmpeg_exe()
    logger.info("Usando FFmpeg: %s", ffmpeg_exe)

    if args.rehacer_subtitulos:
        return run_reburn_subtitles(args, ffmpeg_exe)

    if args.limit < 1:
        logger.error("--limit debe ser >= 1.")
        return 1

    estado = load_estado(args.estado)
    song_packages = discover_song_packages(args.canciones_dir)
    if args.cancion:
        needle = args.cancion.lower()
        song_packages = [pkg for pkg in song_packages if needle in pkg.name.lower()]

    pending = [
        pkg
        for pkg in song_packages
        if args.reprocess or estado["canciones"].get(pkg.name, {}).get("status") != "completado"
    ]

    if not pending:
        logger.info("No hay canciones pendientes en '%s'.", args.canciones_dir)
        return 0

    to_process = pending[: args.limit]
    logger.info(
        "Pendientes: %d | Procesando en esta ejecución: %d",
        len(pending),
        len(to_process),
    )

    # Etapa 1: Transcripción (Whisper) + Storyboard y refinamiento de prompts (LLM)
    # Se libera Whisper y el LLM antes de cargar FLUX.2 [Klein] 4B para optimizar RAM en M1.
    logger.info("Cargando modelo Whisper '%s' (cpu)...", args.whisper_model)
    whisper_model = whisper.load_model(args.whisper_model, device="cpu")
    prepared_songs: list[PreparedSong] = []
    exit_code = 0

    for song in to_process:
        logger.info(
            "=== Preparando storyboard: %s (audio=%s, portada=%s, srt=%s) ===",
            song.name,
            song.audio_path.name,
            song.cover_path.name if song.cover_path else "ninguna",
            song.srt_path.name if song.srt_path else "ninguno",
        )
        try:
            prepared = prepare_song_storyboard(
                song=song,
                output_dir=args.output_dir,
                temp_dir=args.temp_dir,
                ffmpeg_exe=ffmpeg_exe,
                whisper_model=whisper_model,
                prompt_llm=None if args.no_llm else args.prompt_llm,
            )
            prepared_songs.append(prepared)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Error preparando '%s': %s", song.name, exc)
            estado["canciones"][song.name] = {
                "status": "error",
                "error": str(exc),
                "processed_at": datetime.now(timezone.utc).isoformat(),
            }
            save_estado(args.estado, estado)
            exit_code = 1

    del whisper_model
    liberar_memoria_mps()

    if not prepared_songs:
        cleanup_temp(args.temp_dir)
        return exit_code

    # Etapa 2: Generación de imágenes con FLUX.2 [Klein] 4B + Ensamblaje FFmpeg
    image_pipe = load_image_pipeline(
        args.image_model,
        enable_attention_slicing=args.attention_slicing,
    )
    try:
        for prepared in prepared_songs:
            song_name = prepared.song.name
            logger.info("=== Renderizando video: %s ===", song_name)
            try:
                result = render_prepared_song(
                    prepared=prepared,
                    temp_dir=args.temp_dir,
                    ffmpeg_exe=ffmpeg_exe,
                    image_pipe=image_pipe,
                    inference_steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    width=args.width,
                    height=args.height,
                )
                estado["canciones"][song_name] = result
                logger.info("=== Completado: %s -> %s ===", song_name, result["output"])
            except Exception as exc:  # noqa: BLE001
                logger.exception("Error procesando '%s': %s", song_name, exc)
                estado["canciones"][song_name] = {
                    "status": "error",
                    "error": str(exc),
                    "processed_at": datetime.now(timezone.utc).isoformat(),
                }
                exit_code = 1
            finally:
                save_estado(args.estado, estado)
                liberar_memoria_mps()
    finally:
        del image_pipe
        liberar_memoria_mps()
        cleanup_temp(args.temp_dir)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
