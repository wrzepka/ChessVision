# Specyfikacja Techniczna: Chess Vision Tracker

Dokument określa architekturę, wymagania wobec poszczególnych plików, kontrakty między modułami oraz standardy implementacji.

---

## 1. Cel projektu i twarde ograniczenia

* **Cel:** System wizyjny rozpoznający ruchy szachowe z nagrania wideo tradycyjnej szachownicy, weryfikujący ich zgodność z zasadami gry, prowadzący zapis partii w formacie PGN (notacja SAN) oraz prezentujący stan partii w prostym interfejsie przeprowadzającym analizę zakończonej partii z użyciem silnika Stockfish.
* **Twarde ograniczenie dla części wizyjnej (KRYTYCZNE):** Wyłącznie klasyczne algorytmy przetwarzania obrazu (OpenCV, NumPy, SciPy). **Zakaz używania sieci neuronowych i uczenia głębokiego w detekcji planszy, bierek i ruchów.**
* **Główna filozofia działania:** Śledzenie zmian zajętości i koloru bierek na siatce $8 \times 8$ w stabilnych klatkach wideo, a następnie dopasowywanie zaobserwowanych zmian do listy ruchów legalnych generowanej przez bibliotekę `python-chess`.
* **Założenia wejściowe:**
  * Standardowy zestaw bierek (np. Staunton) i znane ustawienie początkowe.
  * Kamera obejmująca całą szachownicę i bierki: widok z góry (~90°).
  * Przetwarzanie offline (z pliku wideo) lub w czasie rzeczywistym.
* **Priorytet MVP:** Najpierw w pełni działający potok end-to-end (wideo → plansza → bierki → ruchy + ruchy specjalne + walidacja → PGN + podgląd + ewaluacja). Opcjonalne rozszerzenia (np. deklaracja głosowa przy promocji, analiza silnikiem Stockfish) realizowane dopiero po domknięciu MVP.

---

## 2. Podział odpowiedzialności w zespole

| Etap | Właściciel | Moduły | Główne wejście | Główne wyjście |
| :--- | :--- | :--- | :--- | :--- |
| **1. Wykrywanie szachownicy** | `board/` | Klatka BGR z `video/` | `BoardFrame` (siatka $9 \times 9$, wyprostowany obraz `warped`, maska widoczności $8 \times 8$) |
| **2. Wykrywanie bierek**  | `pieces/` | Wyprostowana plansza `warped` + kalibracja | Macierz $8 \times 8$ wartości `CellState` (`EMPTY` / `WHITE` / `BLACK`) oraz detekcja orientacji startowej |
| **3. Wykrywanie ruchu**  | `video/stability.py`, `moves/` | Strumień `BoardFrame` + macierze `CellState` + stan `chess.Board` (odczyt) | Rozpoznany ruch w notacji UCI (np. `"e2e4"`) lub wynik odzyskiwania stanu (`MoveMatch`) |
| **4. Zapis ruchu i UI** || `chess_engine/`, `ui/` | Ruch UCI + wynik analizy + klatka z `board/` | Zaktualizowany stan gry, statusy (`MoveStatus`, `GameStatus`), plik `.pgn`, podgląd partii |
| **Wspólnie** | Cały zespół | `core/`, `config/`, `scripts/`, `tests/` | Nagrania testowe | Kontrakty danych, ewaluacja, raport i prezentacja |

---

## 3. Docelowa struktura projektu

Wszystkie moduły aplikacji żyją w jednym pakiecie `src/chess_tracker/` (istniejący luźny katalog `src/chess_validator/` zostaje wchłonięty do `chess_engine/game_manager.py`, a jego skrypty testowe trafiają do `tests/`):

```text
ChessVision/
├── pyproject.toml
├── README.md
├── specyfikacja_chess_vision.md
├── config/
│   └── default.yaml
├── data/
│   ├── raw_videos/
│   ├── calibration/
│   └── outputs/
├── src/
│   └── chess_tracker/
│       ├── __init__.py
│       ├── main.py
│       ├── config.py
│       ├── core/
│       │   ├── __init__.py
│       │   └── types.py
│       ├── video/
│       │   ├── __init__.py
│       │   ├── reader.py
│       │   └── stability.py
│       ├── board/
│       │   ├── __init__.py
│       │   ├── detector.py
│       │   ├── grid.py
│       │   ├── stability.py
│       │   └── tracker.py
│       ├── pieces/
│       │   ├── __init__.py
│       │   ├── board_state.py
│       │   ├── occupancy.py
│       │   └── classifier.py
│       ├── moves/
│       │   ├── __init__.py
│       │   ├── translator.py
│       │   ├── diff.py
│       │   ├── matcher.py
│       │   ├── special_moves.py
│       │   └── recovery.py
│       ├── chess_engine/
│       │   ├── __init__.py
│       │   ├── game_manager.py
│       │   ├── pgn_exporter.py
│       │   └── analyzer.py          # opcjonalnie (Stockfish)
│       └── ui/
│           ├── __init__.py
│           ├── overlay.py
│           └── viewer.py
├── scripts/
│   ├── calibrate_camera.py
│   ├── debug_pieces.py
│   └── evaluate.py
└── tests/
    ├── test_board_translator.py
    ├── test_move_matcher.py
    ├── test_recovery.py
    ├── test_game_manager.py
    └── test_pgn_exporter.py
```

---

## 4. Kontrakty między modułami i przepływ danych

Aby uniknąć duplikacji typów i rozjazdów między częściami zespołu, wszystkie współdzielone struktury danych są zdefiniowane w jednym miejscu: **`src/chess_tracker/core/types.py`**.

### Wspólne typy (`core/types.py`)
* `BOARD_SIZE: int = 8`
* `CellState(Enum)`: `EMPTY = 0`, `WHITE = 1`, `BLACK = 2`. Jednolita reprezentacja stanu planszy w całym potoku to `np.ndarray` o kształcie `(8, 8)` i `dtype=object` z wartościami `CellState` (zakaz mieszania z `int8` `{-1, 0, 1}`).
* `CellColor(Enum)`: `LIGHT = 0`, `DARK = 1` (z metodą wyznaczania koloru pola z uwzględnieniem `BoardOrientation`, ponieważ dla obrotu o 90° pole `(0, 0)` jest ciemne).
* `BoardOrientation(Enum)`: jedyny enum orientacji w całym projekcie — 4 kierunki (`WHITE_BOTTOM`, `WHITE_TOP`, `WHITE_LEFT`, `WHITE_RIGHT`). Zastępuje zarówno `white_on_top: bool`, jak i dwustanowy `NORMAL/FLIPPED`.
* `BoardFrame` (`@dataclass`): `grid: np.ndarray | None` `(9, 9, 2)`, `warped: np.ndarray | None` `(S, S, 3)`, `squares: np.ndarray | None` `(8, 8)`, `visible: np.ndarray | None` `(8, 8) bool`, `unoccluded: bool` (wszystkie 64 pola widoczne na tej klatce).
* `PiecesCalibration` (`@dataclass`): typowany obiekt zamiast zagnieżdżonych słowników `dict[str, object]`, przechowujący m.in. `occupancy_thresholds: np.ndarray` `(8, 8)`, `empty_references: dict[CellColor, np.ndarray]` oraz `color_threshold: float`.
* `MoveStatus(Enum)`: `OK`, `WRONG_TURN`, `ILLEGAL_MOVE`, `INVALID_FORMAT`, `AMBIGUOUS`, `RECOVERY_NEEDED`.
* `GameStatus` (`@dataclass`): `is_check`, `is_checkmate`, `is_stalemate`, `is_threefold_repetition`, `is_fifty_moves`, `is_insufficient_material`, `result: str` (`"1-0"`, `"0-1"`, `"1/2-1/2"`, `"*"`).
* `MoveMatch` (`@dataclass`): dopasowany ruch `move: chess.Move | None`, `uci: str | None`, `score: float`, `changed_squares: list[tuple[int, int]]`, `recovered_sequence: list[chess.Move] | None`, `note: str | None`.

### Zasady komunikacji (twarde reguły integracji)
1. **Pojedyncza translacja orientacji:** Orientacja planszy (`BoardOrientation`) jest wykrywana raz na pierwszej stabilnej klatce startowej (lub wczytana z konfiguracji). Tłumaczenie między układem obrazu `(row, col)` a współrzędnymi szachowymi (`a1`–`h8`, `chess.Square`) odbywa się wyłącznie w `moves/translator.py` (z którego korzysta też `board/grid.py`). Od wyjścia `moves/` w górę (`chess_engine/`) obowiązują **wyłącznie prawdziwe współrzędne szachowe** — `chess_engine` nigdy nie obraca ruchów drugi raz.
2. **Jeden właściciel `chess.Board`:** Jedynym właścicielem stanu partii (`chess.Board`) jest `GameManager` w `chess_engine/game_manager.py`. Moduł `moves/` (`matcher.py`, `recovery.py`) korzysta z `chess.Board` wyłącznie w trybie odczytu (niemutująca symulacja ruchów), a zmianę stanu partii zatwierdza wyłącznie wywołanie `GameManager.make_move(uci_str)`.
3. **Rozdział widoczności od histerezy:** `board/stability.py` odpowiada za wykrycie, czy wszystkie 64 pola są w danej klatce niezasłonięte ręką (`unoccluded`). `video/stability.py` dokłada histerezę czasową (np. 1.0–2.0 s spokoju i brak różnic między klatkami) i dopiero wtedy emituje stabilną klatkę do `pieces/` i `moves/`.
4. **Brak zależności odwrotnych:** `board/` nie importuje z `pieces/`; `pieces/` nie importuje z `moves/`; żaden moduł logiki nie importuje z `ui/`. Wszystkie współdzielone typy pochodzą z `core/types.py`.

### Przepływ danych w potoku
```text
video/reader.py (frame BGR, frame_idx, timestamp)
   └─► board/tracker.py (grid 9x9, warped, visible 8x8, unoccluded)
         └─► video/stability.py (histereza czasowa -> stabilna klatka)
               ├─ [klatka startowa] pieces/ (detekcja BoardOrientation + kalibracja -> PiecesCalibration)
               └─ [kolejne stabilne] pieces/ (occupancy + classifier -> macierz 8x8 CellState)
                     └─► moves/ (diff -> matcher / special_moves / recovery, odczyt z GameManager.board)
                           └─► chess_engine/game_manager.py (walidacja, aktualizacja chess.Board, GameStatus)
                                 ├─► chess_engine/pgn_exporter.py (zapis .pgn po partii)
                                 └─► ui/overlay.py + ui/viewer.py (podgląd na żywo / wirtualna szachownica)
```

---

## 5. Wytyczne i wymagania dla poszczególnych modułów

### Konfiguracja i punkt wejścia
* **`config/default.yaml`** + **`src/chess_tracker/config.py`**:
  * Centralny plik ze wszystkimi parametrami i progami (zero magicznych liczb w kodzie), ładowany przez `config.py` do typowanych `@dataclass`.
  * Sekcje: `video` (źródło, frame skip, próg różnicy klatek, czas histerezy), `board` (Canny, Shi-Tomasi, Hough, dopasowanie kratki, `detect_every`, `search_margin`, `max_missed`, rozmiar `warp_size`, opcjonalna wymuszona orientacja), `pieces` (`margin_ratio`, `vertical_shift_ratio`, `center_ratio`, percentyle Lab, progi fallback w skali Lab), `moves` (próg pewności dopasowania, głębokość BFS/DFS, domyślna promocja), `pgn` (metadane partii, katalog wyjściowy), `stockfish` (opcjonalna ścieżka i limit czasu).
* **`src/chess_tracker/main.py`**:
  * Punkt wejścia CLI: wczytanie konfiguracji, uruchomienie pełnego potoku przetwarzania, opcjonalne wyświetlenie UI (lub tryb *headless*), a po zakończeniu nagrania wywołanie eksportu PGN (i opcjonalnie analizy Stockfishem).

### Moduł `video/` (Wejście i stabilność czasowa)
* **`reader.py`**: Odczyt klatek z pliku wideo lub kamery (`cv2.VideoCapture`), zwracanie `(frame_idx, timestamp, frame_bgr)`, obsługa opcjonalnego *frame skipping*.
* **`stability.py`**: Filtr stabilności z histerezą czasową — łączy sygnał `BoardFrame.unoccluded` z różnicą obrazu między kolejnymi wyprostowanymi klatkami i przepuszcza klatkę dalej dopiero, gdy plansza jest niezasłonięta i niezmienna przez zadany czas (np. 1.0–2.0 s). Zapewnia odporność na ręce, bierki trzymane w powietrzu i poprawianie bierek (*j'adoube*).

### Moduł `board/` (Wykrywanie szachownicy, siatki i widoczności)
* **`detector.py`**: Preprocessing (skala szarości, GaussianBlur, Canny), narożniki Shi-Tomasi, transformata Hougha oraz filtrowanie linii na podstawie leżących na nich narożników.
* **`grid.py`**: Podział linii na pionowe i poziome, szacowanie okresowości i dopasowanie regularnej kratki wielomianem, wybór okna $9 \times 9$ maksymalizującego kontrast szachownicy (przy jednoczesnym odrzuceniu ramki), maska planszy (`board_mask`) oraz przekształcenie perspektywiczne do kwadratu (`warp_board`). Etykietowanie pól oparte na wspólnym `BoardOrientation` (przez `moves/translator.py`).
* **`stability.py`**: Ocena widoczności poszczególnych pól (`square_visibility`) na podstawie koloru 4 rogów każdego pola w przestrzeni Lab względem mediany jasnych/ciemnych pól bieżącej klatki (odporność na zmiany oświetlenia i detekcja ręki nad planszą).
* **`tracker.py`**: `BoardTracker` — cykliczna redetekcja siatki co `detect_every` klatek z ROI poszerzonym o `search_margin` (powrót do pełnej klatki po `max_missed` nieudanych próbach), korekta drobnych przesunięć kamery/planszy, wywołanie `warp_board` i zwrot `BoardFrame`.

### Moduł `pieces/` (Zajętość, kolor i stan planszy)
* **`board_state.py`**: Wycinanie centralnego/przesuniętego wycinka pola (`extract_cell_crop` z `margin_ratio` i `vertical_shift_ratio`), budowa początkowej macierzy stanu na podstawie `BoardOrientation` (przez `board_to_cell_matrix(chess.Board(), orientation)`), łączenie mapy zajętości i kolorów w macierz $8 \times 8$ `CellState` (`build_board_state`) oraz automatyczna detekcja `BoardOrientation` na klatce startowej.
* **`occupancy.py`**: Analiza każdego z 64 pól osobno w przestrzeni CIELAB — kalibracja wzorców `[L, a, b]` dla pustych pól jasnych (`LIGHT`) i ciemnych (`DARK`) na klatce startowej oraz wyznaczanie zajętości przez N-ty percentyl odległości per-piksel od referencji pola (bez globalnego progowania i bez przestarzałego Canny'ego). Zwraca binarną mapę zajętości `(8, 8) bool`.
* **`classifier.py`**: Określanie koloru bierki (`WHITE` / `BLACK`) na podstawie mediany kanału `L` w przestrzeni CIELAB w centralnej części pola z automatyczną kalibracją progu na klatce startowej (z wykorzystaniem poprawnego `expected_board` dla wykrytej orientacji). Zwraca i przyjmuje typowany obiekt `PiecesCalibration`.

### Moduł `moves/` (Translacja, wnioskowanie o ruchu i odzyskiwanie stanu)
* **`translator.py`**: Jedno źródło prawdy dla konwersji współrzędnych `(row, col)` ↔ `chess.Square` ↔ nazwa pola (`"a1"`–`"h8"`) dla wszystkich 4 wartości `BoardOrientation`, konwersji `chess.Board` → macierz $8 \times 8$ `CellState` (`board_to_cell_matrix`) oraz niemutującej symulacji ruchu (`simulate_move_to_cell_matrix`).
* **`diff.py`**: Porównanie poprzedniej i bieżącej macierzy $8 \times 8$ `CellState` (oraz opcjonalnie różnicy wizualnej wycinków pól w przypadku bicia bierką tego samego koloru lub niejednoznaczności). Brak zmian (np. po *j'adoube*) nie generuje kandydata ruchu.
* **`matcher.py`**: Pobiera listę legalnych ruchów z `GameManager`, symuluje każdy z nich (`simulate_move_to_cell_matrix`) i ocenia zgodność ze stanem obserwowanym:
  * 2 zmienione pola → zwykły ruch lub bicie,
  * 3 zmienione pola → bicie w przelocie (*en passant*),
  * 4 zmienione pola → roszada.
  Wybiera ruch o najwyższym wyniku powyżej progu pewności; przy braku jednoznacznego dopasowania przekazuje sytuację do `recovery.py`.
* **`special_moves.py`**: Wydzielona weryfikacja wzorców dla roszady (krótkiej i długiej), bicia w przelocie oraz promocji piona (domyślnie na hetmana `chess.QUEEN`, z możliwością rozszerzenia o rozpoznawanie figury lub deklarację głosową).
* **`recovery.py`**: Obsługa ruchów nielegalnych, wykonanych poza kolejnością oraz błędów pojedynczego odczytu (zgodnie ze slajdem 15):
  1. Ostrzeżenie — brak aktualizacji stanu partii,
  2. Cofnięcie — powrót planszy do stanu sprzed błędu zamyka incydent bez korekty,
  3. Synchronizacja — przeszukiwanie BFS/DFS na głębokość 1–2 półruchów minimalizujące liczbę pól niezgodnych z oczekiwaną pozycją,
  4. Korekta ręczna — zgłoszenie interwencji użytkownika z adnotacją w PGN.

### Moduł `chess_engine/` (Reguły, walidacja, PGN i opcjonalny Stockfish)
* **`game_manager.py`**: Przejmuje i rozszerza funkcjonalność obecnego `chess_validator`. Wrapper na `chess.Board`:
  * Walidacja ruchów UCI (`make_move(uci_str)`) z rozróżnieniem `MoveStatus.OK`, `MoveStatus.WRONG_TURN`, `MoveStatus.ILLEGAL_MOVE` i `MoveStatus.INVALID_FORMAT`.
  * Wykrywanie stanu gry (`get_game_status() -> GameStatus`): szach, mat, pat, trzykrotne powtórzenie pozycji, reguła 50 posunięć, brak wystarczającego materiału.
  * Udostępnianie listy legalnych ruchów oraz niemutującego podglądu `chess.Board` dla `moves/`.
* **`pgn_exporter.py`**: Budowa i zapis pliku `.pgn` w notacji SAN (`chess.pgn.Game`) wraz z metadanymi (`Event`, `White`, `Black`, `Date`, `Result`), oznaczeniami bić, szachów, mata, roszad, promocji oraz komentarzami (np. o korektach lub ocenach pozycji).
* **`analyzer.py`** *(opcjonalnie — po MVP)*: Integracja ze Stockfishem (`chess.engine.SimpleEngine.popen_uci`) uruchamiana po zakończeniu partii w celu wyliczenia oceny pozycji, najlepszego ruchu i straty centypionów (CPL).

### Moduł `ui/` (Wizualizacja)
* **`overlay.py`**: Przeniesiony z `board/overlay.py` — rysowanie na klatce siatki $9 \times 9$, oznaczeń pól `a1`–`h8`, pól zasłoniętych, statusu stabilności oraz podświetlenia pól zmienionych w ostatnim ruchu.
* **`viewer.py`**: Okno podglądu (lub wyjście konsolowe) prezentujące obraz wideo z nakładką, aktualny stan wirtualnej szachownicy, listę ruchów w notacji SAN oraz komunikaty o błędach i statusie partii.

### Skrypty pomocnicze (`scripts/`) i testy (`tests/`)
* **`scripts/calibrate_camera.py`**: Podgląd na żywo do ustawiania kamery i strojenia parametrów detekcji planszy.
* **`scripts/debug_pieces.py`**: Diagnostyka odległości Lab, jasności i kalibracji progów na pojedynczej klatce.
* **`scripts/evaluate.py`**: Uruchamianie potoku w trybie *headless* na zestawie nagrań testowych (roszady, *en passant*, promocje, ruchy błędne) i raportowanie 3 metryk wymaganych do oceny:
  1. dokładność wykrywania zajętości pól,
  2. odsetek poprawnie rozpoznanych i zapisanych ruchów,
  3. skuteczność wykrywania ruchów błędnych i poza kolejnością.
* **`tests/`**: Testy jednostkowe (`pytest`, uruchamiane bez zależności od OpenCV tam, gdzie to możliwe) dla `translator.py`, `diff.py`, `matcher.py`, `special_moves.py`, `recovery.py`, `game_manager.py` i `pgn_exporter.py`.

---

## 6. Standardy kodowania

1. **Zgodność z Python >= 3.11:** Zgodnie z `pyproject.toml` kod musi działać na Pythonie 3.11+ (nie używać symboli dodanych w 3.13, takich jak `from warnings import deprecated`).
2. **Importy pakietowe:** Wszystkie importy wewnątrz `src/` wyłącznie jako pełne importy pakietowe (`from chess_tracker.core.types import ...`). Zakaz lokalnych importów skryptowych i niestandardowych sufiksów plików typu `_E.py`.
3. **Zero magicznych liczb:** Wszystkie progi i stałe algorytmiczne wczytywane są z `config/default.yaml`.
4. **Pełne typowanie i ujednolicone docstringi:** Każda funkcja i metoda posiada adnotacje typów (Python 3.11+) oraz docstring w spójnym formacie w języku polskim: (`Argumenty:` / `Zwraza:` / `Wyjątki:`):
   ```python
   def extract_cell_crop(
       board: np.ndarray,
       row: int,
       col: int,
       margin_ratio: float,
       vertical_shift_ratio: float = 0.0,
   ) -> np.ndarray:
        """Wyodrębnia przycięty obraz pola z wyprostowanej szachownicy.

        Argumenty:
            board: Obraz przekształconej szachownicy (H x W x C lub H x W).
            row: Indeks wiersza z zakresu [0, BOARD_SIZE - 1].
            col: Indeks kolumny z zakresu [0, BOARD_SIZE - 1].
            margin_ratio: Wewnętrzny margines przycinany z każdej strony w celu uniknięcia linii siatki.
            vertical_shift_ratio: Przesunięcie pionowe wyrażone w wysokości pola (przydatne przy widokach pod kątem).
    
        Zwraca:
            Przycięty fragment obrazu odpowiadający wskazanemu polu.
        """
   ```
5. **Separacja logiki od UI:** Moduły `core/`, `video/`, `board/`, `pieces/`, `moves/`, `chess_engine/` nie mogą wywoływać `cv2.imshow()` ani `cv2.waitKey()`.
6. **Spójność skali progów:** Wartości progów zapasowych (*fallback*) muszą odpowiadać rzeczywistej skali metryk (kanał `L` w OpenCV Lab to `[0, 255]`, odległość euklidesowa w Lab to skala dziesiątek jednostek, a nie `[0.0, 1.0]`).