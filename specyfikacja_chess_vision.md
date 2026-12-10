# Specyfikacja Techniczna: Chess Vision Tracker

Dokument określa architekturę, wymagania wobec poszczególnych plików, kontrakty między modułami oraz standardy implementacji.

## 1. Cel projektu i twarde ograniczenia

* **Cel:** System wizyjny rozpoznający ruchy szachowe z nagrania wideo tradycyjnej szachownicy, weryfikujący ich zgodność z zasadami gry, generujący zapis w formacie PGN (notacja SAN) oraz przeprowadzający analizę zakończonej partii z użyciem silnika Stockfish.

* **Twarde ograniczenie dla części wizyjnej (KRYTYCZNE):** Wyłącznie klasyczne algorytmy przetwarzania obrazu (OpenCV, NumPy, SciPy). **Zakaz używania sieci neuronowych i uczenia głębokiego w detekcji planszy, bierek i ruchów.**

* **Główna filozofia działania:** Śledzenie zmian zajętości i koloru bierek na siatce $8 \times 8$ w stabilnych klatkach wideo, a następnie dopasowywanie zaobserwowanych zmian do listy ruchów legalnych generowanej przez bibliotekę `python-chess`.

* **Założenia wejściowe:**

  * Standardowy zestaw bierek (np. Staunton) i znane ustawienie początkowe.

  * **Kamera umieszczona nad planszą (widok z góry, \~90°)**, obejmująca całą szachownicę (eliminuje zasłanianie pól przez wysokie figury).

  * Przetwarzanie offline (z pliku wideo) lub w czasie rzeczywistym.

## 2. Struktura projektu

```
chess-vision-tracker/
├── pyproject.toml
├── README.md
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
│       ├── video/
│       │   ├── reader.py
│       │   └── stability.py
│       ├── board/
│       │   ├── detector.py
│       │   ├── homography.py
│       │   └── grid.py
│       ├── pieces/
│       │   ├── occupancy.py
│       │   ├── classifier.py
│       │   └── board_state.py
│       ├── moves/
│       │   ├── diff.py
│       │   ├── matcher.py
│       │   ├── special_moves.py
│       │   └── recovery.py
│       ├── chess_engine/
│       │   ├── game_manager.py
│       │   ├── pgn_exporter.py
│       │   └── analyzer.py
│       └── ui/
│           ├── overlay.py
│           └── viewer.py
├── scripts/
│   ├── calibrate_camera.py
│   ├── debug_pieces.py
│   └── evaluate.py
└── tests/

```

## 3. Wytyczne i wymagania dla poszczególnych plików

### Pliki konfiguracyjne i punkt wejścia

* **`config/default.yaml`**:

  * Centralny plik ze wszystkimi parametrami i progami algorytmów (brak twardo zakodowanych „magicznych liczb” w modułach).

  * Musi przechowywać sekcje dla: wideo (frame skip, próg ruchu, czas stabilizacji), detekcji planszy (ROI, Canny, Shi-Tomasi, Hough, rozmiar po homografii), detekcji bierek (marginesy wycinka pola, parametry Canny'ego, progi zapasowe), dopasowania ruchów (głębokość BFS/DFS, domyślna promocja), metadanych PGN oraz konfiguracji Stockfisha (ścieżka do binarki, limit czasu lub głębokość).

* **`src/chess_tracker/main.py`**:

  * Punkt wejścia CLI: wczytanie konfiguracji, uruchomienie głównej pętli potoku przetwarzania (`video` $\rightarrow$ `board` $\rightarrow$ `pieces` $\rightarrow$ `moves` $\rightarrow$ `chess_engine` $\rightarrow$ `ui`), a po zakończeniu nagrania wywołanie eksportu PGN i opcjonalnej analizy Stockfishem.

### Moduł `video/` (Wejście i stabilność obrazu)

* **`reader.py`**:

  * Odpowiada wyłącznie za odczyt klatek z pliku wideo lub kamery (`cv2.VideoCapture`).

  * Zwraca numer klatki, znacznik czasu i obraz BGR; obsługuje opcjonalne pomijanie klatek (*frame skipping*).

* **`stability.py`**:

  * Zapewnia odporność na ręce graczy nad planszą, bierki trzymane w powietrzu i poprawianie bierek (*j'adoube*).

  * Oblicza różnicę między kolejnymi klatkami w obszarze szachownicy.

  * Implementuje histerezę: przekazuje klatkę dalej jako **stabilną** dopiero wtedy, gdy ruch na obrazie ustanie i obraz pozostanie niezmienny przez zadany czas (np. $1.0\text{–}2.0\text{ s}$).

### Moduł `board/` (Wykrywanie szachownicy i siatki)

* **`detector.py`**:

  * Wykrywa linie siatki szachownicy na klatce początkowej/kalibracyjnej.

  * Przetwarzanie: skala szarości, rozmycie Gaussa, maska ROI, detektor krawędzi Canny'ego, detekcja narożników (Shi-Tomasi), transformata Hougha oraz filtrowanie linii na podstawie leżących na nich narożników.

  * Grupuje odfiltrowane linie w dwie prostopadłe rodziny, wybiera $9 \times 9$ linii siatki i wyznacza 4 zewnętrzne narożniki szachownicy.

* **`homography.py`**:

  * Wyznacza macierz homografii z 4 narożników na idealny kwadrat o stałym rozmiarze (z `default.yaml`) i wykonuje `cv2.warpPerspective`.

  * Oblicza homografię raz na starcie, a w trakcie partii zapewnia mechanizm korekty drobnych przesunięć kamery lub planszy.

* **`grid.py`**:

  * Mapuje wyprostowaną planszę $8 \times 8$ na współrzędne szachowe `a1`–`h8` z uwzględnieniem orientacji planszy (rozpoznanie strony białych i czarnych na klatce startowej).

  * Udostępnia konwersję między indeksami macierzy `(row, col)` a notacją szachową (np. `"e2"`).

### Moduł `pieces/` (Zajętość, kolor i stan planszy)

* **`board_state.py`**:

  * Definiuje wspólny kontrakt danych: enum `CellState` (`EMPTY`, `WHITE`, `BLACK`) oraz reprezentację stanu planszy jako macierz $8 \times 8$ (`np.ndarray`) wartości `CellState`.

  * Dostarcza funkcję generującą standardowe ustawienie początkowe, funkcję wycinającą centralny wycinek pola (`extract_cell_crop` z marginesem odcinającym linie siatki; przy widoku z góry bez przesunięcia pionowego) oraz funkcję łączącą mapę zajętości i mapę kolorów w końcowy stan planszy (`build_board_state`).

* **`occupancy.py`**:

  * Analizuje każde z 64 pól **osobno** (bez globalnego progowania całej planszy).

  * Wyznacza miarę zajętości pola na podstawie gęstości krawędzi (Canny) oraz zmienności jasności w przestrzeni CIELAB (odporność na cienie i odblaski przy kamerze z góry).

  * Automatycznie kalibruje próg zajętości na klatce startowej (32 pola zajęte vs 32 puste) i zwraca binarną mapę zajętości $8 \times 8$.

* **`classifier.py`**:

  * Dla pól określa kolor bierki (`WHITE` / `BLACK`) na podstawie mediany jasności kanału `L` w przestrzeni CIELAB w centralnej części wycinka pola.

  * Automatycznie kalibruje próg rozdzielający białe i czarne bierki na klatce startowej.

### Moduł `moves/` (Wnioskowanie o ruchu i odzyskiwanie stanu)

* **`diff.py`**:

  * Porównuje poprzedni i bieżący stan planszy ($8 \times 8$ `CellState`) oraz opcjonalnie różnicę obrazu wyciętych pól.

  * Zwraca listę zmienionych pól wraz z kierunkiem zmiany. Brak zmian (np. po *j'adoube*) nie generuje kandydata ruchu.

* **`matcher.py`**:

  * Pobiera listę legalnych ruchów z `chess_engine` i ocenia zgodność każdego ruchu z zaobserwowanymi zmianami pól:

    * 2 zmienione pola $\rightarrow$ zwykły ruch lub zwykłe bicie,

    * 3 zmienione pola $\rightarrow$ bicie w przelocie (*en passant*),

    * 4 zmienione pola $\rightarrow$ roszada.

  * Wybiera ruch o najwyższym wyniku zgodności powyżej progu pewności; w razie braku dopasowania przekazuje sytuację do `recovery.py`.

* **`special_moves.py`**:

  * Wydzielona logika weryfikacji wzorców zmian pól dla roszady (krótkiej i długiej), bicia w przelocie (*en passant*) oraz promocji piona (domyślnie na hetmana, z miejscem na przyszłe rozszerzenie o rozpoznawanie figury lub głos).

* **`recovery.py`**:

  * Obsługuje ruchy nielegalne, wykonane poza kolejnością oraz błędy pojedynczego odczytu.

  * Jeśli plansza wraca do stanu sprzed błędu — traktuje to jako cofnięcie nielegalnego ruchu.

  * W przypadku rozbieżności uruchamia przeszukiwanie BFS/DFS (głębokość 1–2 półruchów) w celu znalezienia sekwencji legalnych ruchów minimalizującej liczbę niezgodnych pól; w ostateczności zgłasza konieczność korekty ręcznej.

### Moduł `chess_engine/` (Reguły, PGN i Stockfish)

* **`game_manager.py`**:

  * Wrapper na `chess.Board` z biblioteki `python-chess`.

  * Zarządza stanem partii, udostępnia legalne ruchy, waliduje kolejność, wykrywa szach, mat, pat oraz remisy wynikające z zapisu (trzykrotne powtórzenie pozycji, reguła 50 posunięć, brak materiału).

* **`pgn_exporter.py`**:

  * Buduje i zapisuje plik `.pgn` w notacji SAN (z oznaczeniami bić, szachów, mata, roszad, promocji) wraz z metadanymi i wynikiem partii.

  * Obsługuje dołączanie komentarzy z oceną pozycji (np. `[%eval ...]`) oraz adnotacji o korektach.

* **`analyzer.py`**:

  * Integruje silnik Stockfish poprzez `chess.engine.SimpleEngine.popen_uci` z `python-chess`.

  * Uruchamiany **po wyeksportowaniu / zakończeniu partii**: przechodzi przez zapisane ruchy, wylicza ocenę pozycji (centypiony lub mat w $N$), najlepszy ruch silnika oraz stratę centypionów (CPL) do klasyfikacji błędów (niedokładność, błąd, podstawka).

  * Zwraca podsumowanie analizy oraz opcjonalnie wzbogaca plik PGN o komentarze oceny.

### Moduł `ui/` (Wizualizacja)

* **`overlay.py`**:

  * Nakłada na klatkę wideo siatkę planszy, oznaczenia pól oraz podświetlenie pól zmienionych w ostatnim ruchu.

* **`viewer.py`**:

  * Wyświetla okno podglądu wideo z nakładką, aktualny stan wirtualnej szachownicy, listę ruchów w SAN oraz komunikaty o błędach/statusie partii.

### Skrypty pomocnicze (`scripts/`) i testy (`tests/`)

* **`scripts/calibrate_camera.py`**: Narzędzie z podglądem na żywo do ustawiania kamery nad planszą i strojenia parametrów Canny'ego, Hougha oraz homografii.

* **`scripts/debug_pieces.py`**: Narzędzie diagnostyczne do weryfikacji zajętości, jasności w Lab oraz kalibracji progów na pojedynczej klatce.

* **`scripts/evaluate.py`**: Skrypt uruchamiający potok w trybie *headless* na zestawie nagrań testowych i wyliczający metryki do raportu (dokładność pól, poprawność ruchów, wykrywanie błędów).

* **`tests/`**: Testy jednostkowe (`pytest`) dla logiki dopasowania ruchów, ruchów specjalnych, odzyskiwania stanu oraz eksportu PGN (działające bez zależności od OpenCV).

## 4. Standardy kodowania 

1. **Zero magicznych liczb:** Wszystkie progi i stałe algorytmiczne wczytywane są z `config/default.yaml`.

2. **Pełne typowanie:** Każda funkcja i metoda musi posiadać adnotacje typów (Python 3.10+) wraz z komentarzami dokumentującymi działanie danej metody/funkcji np.     """

       Extracts cell crop from the chess board array.

       Arguments:

           board: Warped chess board image (H x W x C or H x W).

           row: Row index in range \[0, BOARD_SIZE - 1\].

           col: Column index in range \[0, BOARD_SIZE - 1\].

           margin_ratio: Inner margin trimmed on each side of the cell to avoid grid lines.

           vertical_shift_ratio: Vertical offset in cell heights (useful for angled views).

       Returns:

           Cropped sub-image for the requested cell.

       """.

3. **Separacja logiki od UI:** Moduły `video/`, `board/`, `pieces/`, `moves/`, `chess_engine/` nie mogą wywoływać `cv2.imshow()` ani `cv2.waitKey()`.

4. **Logowanie:** Zamiast `print()` w kodzie produkcyjnym używać standardowego modułu `logging`.

5. **Spójność skali progów:** Wartości progów zapasowych (*fallback*) muszą odpowiadać rzeczywistej skali metryk (np. kanał `L` w OpenCV Lab to `[0, 255]`, a gęstość krawędzi to `[0.0, 1.0]`).