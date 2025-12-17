# Live RU/UA to PL Subtitles

Skrypt Pythona do generowania czytelnych napisów z livestreamów w języku ukraińskim lub rosyjskim. Przetwarza audio z wirtualnego kabla (VB-Audio), transkrybuje za pomocą Whisper (whisper.cpp), tłumaczy na polski przy użyciu DeepL (preferowane) lub Argos (awaryjnie), i wyświetla napisy w większych blokach.

## Opis

- **Źródło audio**: CABLE Output (VB-Audio Virtual Cable) – np. z YouTube.
- **Transkrypcja**: Whisper-stream (z whisper.cpp) do rozpoznawania mowy.
- **Tłumaczenie**:
  - Głównie DeepL (RU/UA → PL).
  - Awaryjnie Argos (RU → EN → PL).
- **Napisy**: Wyświetla oryginalny tekst UA/RU, a po chwili tłumaczenie PL z informacją o opóźnieniu.
- **Filtrowanie**: Usuwa halucynacje, powtórzenia, meta-teksty (np. [Субтитри ...]).

Skrypt działa w trybie kontekstowym, czekając na pełne zdania lub dłuższe fragmenty przed wyświetleniem bloku.

## Wymagania

- **Python**: 3.8+ (testowane na 3.12).
- **Biblioteki Python**:
  - `requests` (do DeepL).
  - `argostranslate` (opcjonalnie, do fallbacku).
- **Whisper**: whisper-stream.exe z whisper.cpp (wersja z GPU zalecana).
  - Pobierz z: [whisper.cpp](https://github.com/ggerganov/whisper.cpp).
  - Model: ggml-medium-q5_0.bin (lub inny).
- **VB-Audio Virtual Cable**: Do przekierowania audio z przeglądarki do skryptu.
  - Pobierz z: [VB-Audio](https://vb-audio.com/Cable/).
- **DeepL API Key**: Darmowy klucz z [DeepL API Free](https://www.deepl.com/pro-api).
- **Opcjonalnie**: CUDA dla Whisper (przyspieszenie GPU).

## Instalacja

1. Sklonuj repozytorium:
   ```
   git clone https://github.com/twoj-username/live-ru-pl-subtitles.git
   cd live-ru-pl-subtitles
   ```

2. Zainstaluj zależności Pythona:
   ```
   pip install requests argostranslate
   ```

3. Pobierz i skonfiguruj Whisper:
   - Pobierz whisper.cpp i skompiluj whisper-stream.exe (lub użyj gotowej binarki).
   - Umieść w katalogu `whisper_gpu/whisper-cublas-12.4.0-bin-x64/Release` (relative do skryptu).
   - Pobierz model GGML i umieść w `models/` wewnątrz katalogu Whisper.

4. Zainstaluj VB-Audio Virtual Cable i ustaw YouTube (lub inne źródło) na odtwarzanie przez CABLE Input.

5. Ustaw klucz DeepL:
   - W zmiennej środowiskowej: `export DEEPL_API_KEY="twój-klucz:fx"`
   - Lub bezpośrednio w skrypcie (niezalecane ze względów bezpieczeństwa).

## Użycie

1. Uruchom skrypt:
   ```
   python live_ru_pl.py
   ```

2. Odtwarzaj livestream w przeglądarce z audio przekierowanym do VB-Audio CABLE Input.

3. Skrypt wyświetli transkrypcję i tłumaczenia w konsoli.

Przerwij działanie za pomocą Ctrl+C.

## Konfiguracja

Edytuj zmienne na górze pliku `live_ru_pl.py`:

- **DEBUG_***: Włącz/wyłącz logi debugujące.
- **WHISPER_DIR, WHISPER_EXE, WHISPER_MODEL**: Ścieżki do Whisper.
- **LANG_CODE**: "ru" (rosyjski), "uk" (ukraiński) lub "auto".
- **STEP_MS, LENGTH_MS**: Parametry okna audio dla Whisper.
- **MIN_WORDS_TO_FLUSH, MIN_CHARS_TO_FLUSH**: Minimalny rozmiar bloku do wyświetlenia.
- **MAX_SILENCE_SECONDS**: Maksymalna cisza przed wymuszeniem wyświetlenia.
- **DEEPL_API_KEY**: Klucz API (domyślnie z env).

Dla Argos: Modele pobierane automatycznie przy pierwszym użyciu.

## Debugowanie i Logi

- Ustaw `DEBUG_RAW = True` itp. na górze skryptu, aby zobaczyć surowe dane.
- Sprawdź konsolę na błędy (np. brak klucza DeepL, problemy z audio).
- Jeśli Whisper nie działa: Sprawdź indeks urządzenia audio (`INPUT_DEVICE_INDEX = "0"`).

## Ograniczenia

- Zależny od jakości audio i modelu Whisper.
- DeepL ma limity darmowego API (500k znaków/miesiąc).
- Argos jest wolniejszy i mniej dokładny (RU → EN → PL).
- Brak GUI – działa w konsoli.

## Licencja

MIT License. Szczegóły w pliku LICENSE (jeśli dodany).

## Autor

KaraczanRaszejski – skontaktuj się przez GitHub Issues w razie problemów.