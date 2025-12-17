#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
live_ru_pl.py

Czytelne napisy z ukraińskiego / rosyjskiego livestreamu:
- audio z CABLE Output (VB-Audio Virtual Cable)
- transkrypcja przez whisper-stream.exe (whisper.cpp, whisper-stream)
- tłumaczenie:
    1) DeepL -> polski (preferowane)
    2) awaryjnie Argos (ru->en->pl)
- napisy rzadziej, większe bloki (czeka na kropki / dłuższe fragmenty)
- wypisuje:
    1) oryginał UA/RU od razu gdy blok jest gotowy
    2) po chwili dopisuje tłumaczenie PL z informacją o opóźnieniu
"""

import os
import re
import sys
import time
import subprocess
from collections import deque
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()  # Ładuje .env do os.environ

# ------------------------------------------------------------------
# DEBUG – WŁĄCZ / WYŁĄCZ SZCZEGÓŁOWE LOGI
# ------------------------------------------------------------------

DEBUG_RAW = False      # surowe linie z whisper-stream
DEBUG_PARSE = False    # co zostało rozpoznane jako tekst UA/RU
DEBUG_FLOW = False     # momenty flush, info o blokach
DEBUG_TIMINGS = False  # momenty flush, info o blokach

# ------------------------------------------------------------------
# ŚCIEŻKI – LICZONE WZGLĘDEM TEGO PLIKU
# ------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# katalog z whisper-stream.exe
WHISPER_DIR = BASE_DIR / "whisper_gpu" / "whisper-cublas-12.4.0-bin-x64" / "Release"

# pełna ścieżka do exe i modelu
WHISPER_EXE = WHISPER_DIR / "whisper-stream.exe"
WHISPER_MODEL = WHISPER_DIR / "models" / "ggml-medium-q5_0.bin"

# ------------------------------------------------------------------
# KONFIGURACJA WHISPER
# ------------------------------------------------------------------

INPUT_DEVICE_INDEX = "0"   # 0 = CABLE Output (VB-Audio Virtual Cable)
LANG_CODE = "ru"           # rosyjski; możesz zmienić na "uk" lub "auto"
# LANG_CODE = "auto"           # rosyjski; możesz zmienić na "uk" lub "auto"

STEP_MS = "4000"
LENGTH_MS = "14000"
THREADS = "6"
KEEP_SEC = "0"             # 0 = brak kontekstu z poprzedniego okna

# ------------------------------------------------------------------
# USTAWIENIA BLOKÓW / NAPISÓW
# ------------------------------------------------------------------

MIN_WORDS_TO_FLUSH = 18
MIN_CHARS_TO_FLUSH = 60
MAX_BLOCK_CHARS = 420
MAX_SILENCE_SECONDS = 7.0  # po dłuższej ciszy i tak flush

SENTENCE_END_RE = re.compile(r"[.!?…]\s*$")
WHITESPACE_RE = re.compile(r"\s+")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")        # usuwanie sekwencji ANSI
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")          # cyrylica (ukraiński / rosyjski)

# --- ANTY-HALUCYNOWANIE – wycinanie meta typu [Субтитри ...], [Ukraїner ...] ---
META_BRACKET_RE = re.compile(r"\[[^\]]*\]")

# typowe słowa-klucze z napisów / meta (po wycięciu nawiasów i tak czasem zostają)
META_KEYWORDS = (
    "ukraїner",
    "експедиці",
    "субтитри",
    "napisy",
    "відео під час підтримки",
    "виконали",
)

# ------------------------------------------------------------------
# KONFIGURACJA DEEPL
# ------------------------------------------------------------------

DEEPL_API_KEY = os.environ.get(
    "DEEPL_API_KEY")

if not DEEPL_API_KEY:
    print("Brak DEEPL_API_KEY – ustaw zmienną środowiskową lub plik .env", file=sys.stderr)

DEEPL_ENDPOINT = "https://api-free.deepl.com/v2/translate"

try:
    import requests  # type: ignore
except ImportError:
    requests = None

# ------------------------------------------------------------------
# ARGOS – AWARYJNY BACKUP
# ------------------------------------------------------------------

try:
    import argostranslate.package as argos_package
    import argostranslate.translate as argos_translate
except ImportError:
    argos_package = None
    argos_translate = None


def normalize_text(s: str) -> str:
    return WHITESPACE_RE.sub(" ", s.strip().lower())


def is_similar(a: str, b: str, threshold: float = 0.70) -> bool:
    """
    Mocniejsze wykrywanie duplikatów między blokami:
    - patrzymy na substring (krótszy prawie cały w dłuższym),
    - patrzymy na Jaccarda po SŁOWACH (nie po znakach),
    - wymagamy też podobnej długości (żeby nie kasować zupełnie nowych kwestii).
    threshold obniżony do 0.70 -> agresywniejsze kasowanie powtórek.
    """
    na, nb = normalize_text(a), normalize_text(b)
    if not na or not nb:
        return False

    if na == nb:
        return True

    short, long_ = (na, nb) if len(na) <= len(nb) else (nb, na)
    len_ratio = len(short) / max(len(long_), 1)

    # Ten sam tekst + kilka słów różnicy
    if len(short) >= 20 and short in long_ and len_ratio >= 0.6:
        return True

    # Jaccard po słowach
    words_a = set(na.split())
    words_b = set(nb.split())
    inter = len(words_a & words_b)
    union = len(words_a | words_b)
    if union == 0:
        return False
    jaccard = inter / union

    return jaccard >= threshold and len_ratio >= 0.6


def looks_like_noise(text: str) -> bool:
    """
    Filtrowanie śmieci:
    - bardzo krótkie, mało liter
    - same nawiasy / opisy dźwięków itd.
    """
    t = text.strip()
    if not t:
        return True

    # dużo nawiasów + mało normalnych słów -> traktuj jako meta/śmieci
    bracket_chars = t.count("[") + t.count("]")
    if bracket_chars >= len(t) * 0.4:
        return True

    words = re.findall(r"\w+", t, flags=re.UNICODE)
    if len(words) < 3 and len(t) < 25:
        return True

    letters = sum(ch.isalpha() for ch in t)
    if letters and letters < len(t) * 0.3:
        return True

    # Meta-słowa typu "Ukraїner", "Субтитри" w krótkim fragmencie
    low = t.lower()
    if any(kw in low for kw in META_KEYWORDS) and len(words) <= 8:
        return True

    return False


SENTENCE_SPLIT_RE = re.compile(r"([^.!?…]+[.!?…])", re.UNICODE)


def collapse_word_runs(text: str, max_run: int = 2) -> str:
    """
    Usuwa zbyt długie ciągi tego samego słowa (np. 'dzięki dzięki dzięki dzięki')
    zostawiając max_run powtórzeń.
    Działa językowo neutralnie (PL/RU/UA).
    """
    tokens = text.split()
    if not tokens:
        return text

    new_tokens = []
    prev_base = None
    run_len = 0

    for tok in tokens:
        base = re.sub(r"[.,!?…;:]+$", "", tok).lower()
        if base == prev_base:
            run_len += 1
        else:
            run_len = 1
            prev_base = base

        if run_len <= max_run:
            new_tokens.append(tok)

    return " ".join(new_tokens)


def collapse_repeated_sentences_pl(text: str) -> str:
    """
    Usuwa identyczne (po uproszczeniu) sąsiednie zdania w tekście PL,
    np. 'Dziękuję za uwagę. Dziękuję za uwagę.' -> jedna kopia.
    """
    parts = SENTENCE_SPLIT_RE.findall(text)
    if not parts:
        # jak nie potrafimy sensownie pociąć na zdania, tylko kasujemy długie runy słów
        return collapse_word_runs(text, max_run=2)

    out_parts = []
    prev_norm = None

    for p in parts:
        stripped = p.strip()
        if not stripped:
            continue
        norm = normalize_text(stripped)
        if prev_norm is not None and norm == prev_norm:
            # to samo zdanie co poprzednie – pomijamy
            continue
        out_parts.append(stripped)
        prev_norm = norm

    result = " ".join(out_parts)
    return collapse_word_runs(result, max_run=2)


def cleanup_pl_text(text: str) -> str:
    """Filtr sprzątający PL: usuwa powtórzone zdania / wyrazy."""
    return collapse_repeated_sentences_pl(text).strip()


def cleanup_ru_ua_text(text: str) -> str:
    """
    Sprzątanie tekstu RU/UA:
    - usuwa meta-napisy w nawiasach kwadratowych [ ... ],
    - czyści nadmiar spacji,
    - ogranicza powtarzanie pojedynczych słów (anty-jąkanie).
    Jeśli po sprzątaniu nic nie zostaje -> traktujemy jako szum/meta.
    """
    # wytnij wszystko w [ ... ]
    text = META_BRACKET_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return ""
    # przytnij powtarzające się wyrazy
    text = collapse_word_runs(text, max_run=2)
    return text.strip()


# ------------------------------------------------------------------
# TŁUMACZENIE – DEEPL
# ------------------------------------------------------------------

def deepl_translate(text: str, src_hint: str | None = None) -> str | None:
    """
    Tłumaczenie tekstu na polski przez DeepL.
    src_hint: 'RU' / 'UK' / 'EN' – tylko jako hint, DeepL i tak potrafi auto-detekcję.
    Zwraca: przetłumaczony tekst albo None przy błędzie.
    """
    if not DEEPL_API_KEY or requests is None:
        if DEBUG_FLOW:
            print("[DEBUG] DeepL niedostępny (brak klucza lub requests).", file=sys.stderr)
        return None

    params = {
        "auth_key": DEEPL_API_KEY,
        "text": text,
        "target_lang": "PL",
    }
    if src_hint in ("RU", "UK", "EN"):
        params["source_lang"] = src_hint

    try:
        resp = requests.post(DEEPL_ENDPOINT, data=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        translations = data.get("translations") or []
        if not translations:
            if DEBUG_FLOW:
                print("[DEBUG] DeepL: brak pola 'translations' w odpowiedzi.", file=sys.stderr)
            return None
        out = " ".join(t.get("text", "") for t in translations)
        return WHITESPACE_RE.sub(" ", out).strip()
    except Exception as e:
        print(f"Błąd DeepL: {e}", file=sys.stderr)
        return None


# ------------------------------------------------------------------
# ARGOS – BACKUP RU->EN->PL
# ------------------------------------------------------------------

def init_argos_ru_en_pl():
    """Próbuje wyciągnąć z Argosa modele ru->en i en->pl."""
    if argos_translate is None:
        if DEBUG_FLOW:
            print("[DEBUG] Argos nie jest zainstalowany (brak modułu).", file=sys.stderr)
        return None, None

    try:
        langs = argos_translate.get_installed_languages()
    except Exception as e:
        print(f"Błąd Argos (get_installed_languages): {e}", file=sys.stderr)
        return None, None

    def find_lang(code: str):
        for lang in langs:
            if getattr(lang, "code", None) == code:
                return lang
        return None

    ru = find_lang("ru")
    en = find_lang("en")
    pl = find_lang("pl")

    if ru is None or en is None or pl is None:
        print("Argos: brak któregoś z języków ru/en/pl – fallback może nie działać.", file=sys.stderr)
        return None, None

    try:
        ru_en = ru.get_translation(en)
        en_pl = en.get_translation(pl)
        if DEBUG_FLOW:
            print("[DEBUG] Argos: znaleziono modele ru->en i en->pl.", file=sys.stderr)
        return ru_en, en_pl
    except Exception as e:
        print(f"Błąd inicjalizacji Argos (ru->en / en->pl): {e}", file=sys.stderr)
        return None, None


def argos_translate_ru_pl(text: str, ru_en, en_pl) -> str | None:
    """Awaryjne tłumaczenie RU/UA (jak się da) -> EN -> PL przez Argos."""
    if ru_en is None or en_pl is None:
        return None
    try:
        en = ru_en.translate(text)
        pl = en_pl.translate(en)
        return WHITESPACE_RE.sub(" ", pl).strip()
    except Exception as e:
        print(f"Błąd tłumaczenia Argos: {e}", file=sys.stderr)
        return None


# ------------------------------------------------------------------
# EKSTRAKCJA TEKSTU Z LINII WHISPERA
# ------------------------------------------------------------------

def extract_transcript(line: str) -> tuple[str | None, str | None]:
    """
    Próbuje wyciągnąć z linii tekst transkrypcji:
    Zwraca: (content, lang_hint)
      - content: tekst UA/RU
      - lang_hint: "UK" / "RU" / None
    """
    original = line.rstrip("\r\n")

    if DEBUG_RAW:
        print(f"[RAW] {repr(original)}")

    # usuń sekwencje ANSI (kolory, czyszczenie linii)
    cleaned = ANSI_RE.sub("", original).strip()

    if not cleaned:
        return None, None

    low = cleaned.lower()

    # typowe logi whispera – ignorujemy jako tekst:
    if (
        low.startswith("ggml_")
        or low.startswith("whisper_")
        or low.startswith("init:")
        or low.startswith("sdl_main:")
        or low.startswith("device ")
        or low.startswith("usage:")
        or "cuda" in low
        or "vmm:" in low
        or "samples (" in low
    ):
        if DEBUG_FLOW:
            print(f"[DEBUG] log whispera (pomijam jako tekst): {cleaned}")
        return None, None

    # w poprzednich wersjach używaliśmy prefiksów UA:/RU:
    if cleaned.startswith("UA:"):
        return cleaned[3:].strip(), "UK"
    if cleaned.startswith("RU:"):
        return cleaned[3:].strip(), "RU"

    # Heurystyka: jeśli jest cyrylica -> to jest tekst mówiony
    if CYRILLIC_RE.search(cleaned):
        if DEBUG_PARSE:
            print(f"[PARSE] wykryty tekst UA/RU: {cleaned}")
        # Podpowiedź języka dla tłumacza na podstawie aktualnego LANG_CODE.
        # Jeśli w configu na górze pliku ustawisz LANG_CODE = "ru", tu podpowiadamy "RU",
        # dla "uk" – "UK". W innych przypadkach pozwalamy DeepL-owi samodzielnie
        # rozpoznać język źródłowy.
        if LANG_CODE.lower().startswith("ru"):
            lang_hint = "RU"
        elif LANG_CODE.lower().startswith("uk"):
            lang_hint = "UK"
        else:
            lang_hint = None
        return cleaned, lang_hint

    # Jeśli brak cyrylicy – prawdopodobnie nie interesuje nas jako główny tekst
    if DEBUG_PARSE:
        print(f"[PARSE] brak cyrylicy – pomijam jako transkrypt: {cleaned}")
    return None, None


# ------------------------------------------------------------------
# GŁÓWNA PĘTLA
# ------------------------------------------------------------------

def run():
    print("=== TRYB KONTEKSTOWY (UA/RU -> PL, DeepL + Argos fallback) ===")
    print("Źródło dźwięku: CABLE Output (VB-Audio Virtual Cable).")
    print("Upewnij się, że YouTube gra na CABLE Input.\n")

    if DEEPL_API_KEY and requests:
        print("DeepL: AKTYWNY (klucz znaleziony w DEEPL_API_KEY).")
    else:
        print("DeepL: NIEAKTYWNY – ustaw zmienną środowiskową DEEPL_API_KEY.")
    print("Argos: używany tylko awaryjnie.\n")
    print("Przerwij działanie Ctrl+C.\n")

    print(f"[INFO] WHISPER_EXE   = {WHISPER_EXE}")
    print(f"[INFO] WHISPER_MODEL = {WHISPER_MODEL}")
    print(f"[INFO] WHISPER_DIR   = {WHISPER_DIR}\n")

    if not WHISPER_EXE.is_file():
        print(f"❌ Nie znaleziono whisper-stream.exe:\n   {WHISPER_EXE}", file=sys.stderr)
        return

    if not WHISPER_MODEL.is_file():
        print(f"❌ Nie znaleziono modelu Whisper:\n   {WHISPER_MODEL}", file=sys.stderr)
        return

    ru_en, en_pl = init_argos_ru_en_pl()

    whisper_cmd = [
        str(WHISPER_EXE),
        "-m", str(WHISPER_MODEL),
        "-l", LANG_CODE,
        "--step", STEP_MS,
        "--length", LENGTH_MS,
        "--keep", KEEP_SEC,          # brak kontekstu między oknami
        "-c", INPUT_DEVICE_INDEX,
        "-t", THREADS,
    ]

    print("[INFO] Komenda Whisper:")
    print("      " + " ".join(whisper_cmd) + "\n")

    try:
        proc = subprocess.Popen(
            whisper_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            universal_newlines=True,
            encoding="utf-8",
            errors="ignore",
            cwd=str(WHISPER_DIR),
        )
    except FileNotFoundError:
        print("❌ Nie mogę uruchomić whisper-stream.exe – sprawdź WHISPER_EXE.", file=sys.stderr)
        return

    buffer_text = ""
    buffer_lang_hint: str | None = None
    block_start_ts: float | None = None
    last_line_ts: float | None = None

    last_blocks_ru: deque[str] = deque(maxlen=8)
    last_blocks_pl: deque[str] = deque(maxlen=8)

    def flush(reason: str = ""):
        nonlocal buffer_text, buffer_lang_hint, block_start_ts, last_line_ts

        text_ru = buffer_text.strip()
        if DEBUG_FLOW:
            print(f"[DEBUG] flush(reason={reason!r}), buffer='{text_ru[:60]}...'")

        if not text_ru:
            buffer_text = ""
            buffer_lang_hint = None
            block_start_ts = None
            last_line_ts = None
            return

        # wyczyść bufor na nowy blok
        buffer_text = ""
        lang_hint_for_block = buffer_lang_hint
        buffer_lang_hint = None

        # --- ANTY-HALUCYNOWANIE / ANTY-POWTÓRZENIA NA POZIOMIE RU/UA ---
        # 1) wywal meta typu [Субтитри ...], [Ukraїner ...]
        # 2) zbij nadmiarowe powtórzenia pojedynczych słów
        text_ru = cleanup_ru_ua_text(text_ru)

        if DEBUG_FLOW:
            print(f"[DEBUG] po cleanup_ru_ua_text='{text_ru[:60]}...'")

        # po sprzątaniu może zostać pusty string -> traktujemy jako szum/meta
        if not text_ru or looks_like_noise(text_ru):
            if DEBUG_FLOW:
                print("[DEBUG] blok uznany za 'noise/meta' – pomijam.")
            block_start_ts = None
            last_line_ts = None
            return

        # anty-duplikaty między blokami RU
        for h in last_blocks_ru:
            if is_similar(text_ru, h):
                if DEBUG_FLOW:
                    print("[DEBUG] blok bardzo podobny do poprzedniego – pomijam (duplikat).")
                block_start_ts = None
                last_line_ts = None
                return

        # 1) Oryginał UA/RU
        t_ru_print = time.time()
        ru_latency = 0.0
        if block_start_ts is not None:
            ru_latency = t_ru_print - block_start_ts

        ts_ru = datetime.now().strftime("%H:%M:%S")
        if DEBUG_TIMINGS:
            print(f"[{ts_ru}] (UA/RU blok gotowy, od audio ~ {ru_latency:.2f}s)")

        print(f"UA/RU: {text_ru}")
        sys.stdout.flush()

        # zapamiętaj blok RU do anty-duplikacji
        last_blocks_ru.append(text_ru)

        # 2) Tłumaczenie
        t0 = time.time()
        pl_text = deepl_translate(text_ru, lang_hint_for_block)
        used = "DeepL"
        if not pl_text:
            pl_text = argos_translate_ru_pl(text_ru, ru_en, en_pl)
            used = "Argos" if pl_text else "Brak"

        if not pl_text:
            print("Nie udało się przetłumaczyć bloku (DeepL ani Argos).", file=sys.stderr)
        else:
            # --- ANTY-POWTÓRZENIA W POLSKIM ---
            pl_text = cleanup_pl_text(pl_text)

            last_blocks_pl.append(pl_text)

            t1 = time.time()
            latency_from_audio = 0.0
            if block_start_ts is not None:
                latency_from_audio = t1 - block_start_ts
            latency_from_ru = t1 - t_ru_print

            ts_pl = datetime.now().strftime("%H:%M:%S")
            if DEBUG_TIMINGS:
                print(
                    f"[{ts_pl}] ({used}, od audio ~ {latency_from_audio:.2f}s, "
                    f"od UA/RU ~ {latency_from_ru:.2f}s)"
                )

            print(f"PL   : {pl_text}")
            print("-" * 80)
            sys.stdout.flush()

        block_start_ts = None
        last_line_ts = None

    try:
        if proc.stdout is None:
            print("❌ Brak stdout z whisper-stream.exe.", file=sys.stderr)
            return

        for raw_line in proc.stdout:
            if not raw_line:
                continue

            content, lang_hint = extract_transcript(raw_line)
            if content is None:
                continue

            now = time.time()

            if not buffer_text:
                buffer_lang_hint = lang_hint
                block_start_ts = now
                if DEBUG_FLOW:
                    print(f"[DEBUG] start nowego bloku, lang_hint={lang_hint}")
            elif (
                last_line_ts is not None
                and now - last_line_ts > MAX_SILENCE_SECONDS
                and len(buffer_text) >= MIN_CHARS_TO_FLUSH
            ):
                if DEBUG_FLOW:
                    print(f"[DEBUG] długa przerwa ({now - last_line_ts:.2f}s) – flush poprzedniego bloku.")
                flush("timeout")
                buffer_lang_hint = lang_hint
                block_start_ts = now

            if buffer_text:
                buffer_text += " "
            buffer_text += content
            last_line_ts = now

            if DEBUG_FLOW:
                print(f"[DEBUG] buffer len={len(buffer_text)}, last fragment='{content[:40]}...'")

            word_count = len(re.findall(r"\w+", buffer_text, flags=re.UNICODE))
            if (
                (SENTENCE_END_RE.search(content) and word_count >= MIN_WORDS_TO_FLUSH)
                or len(buffer_text) >= MAX_BLOCK_CHARS
            ):
                if DEBUG_FLOW:
                    print("[DEBUG] warunki flush spełnione (kropka / max rozmiar).")
                flush("end_or_size")

        if DEBUG_FLOW:
            print("[DEBUG] stdout whisper-stream zakończony – flush EOF.")
        flush("eof")

    except KeyboardInterrupt:
        print("\nPrzerwano przez użytkownika (Ctrl+C).")
        try:
            proc.terminate()
        except Exception:
            pass
    finally:
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass


if __name__ == "__main__":
    run()
