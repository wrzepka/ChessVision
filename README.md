Przykładowa struktura (prawdopodobnie będzie zmieniana :D)
```
chess-vision-tracker/
├── pyproject.toml
├── README.md
├── config/
│   └── default.yaml # Parametry algorytmów, wrzucone do jednego pliku.
├── data/
│   ├── raw_videos/ # Baza nagrań.
│   ├── calibration/ # Klatki referencyjne / wzorce do testów kalibracji parametrów z default.yaml.
│   └── outputs/ # Wszelkie logi, efekty przetwarzania etc.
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
│       │   └── pgn_exporter.py
│       └── ui/
│           ├── overlay.py
│           └── viewer.py
├── scripts/
│   ├── calibrate_camera.py # pomocniczy skrypt do podglądu detekcji krawędzi, linii Hougha i homografii podczas ustawiania kamery/nagrania.
│   └── evaluate.py # skrypt do zbiorczego odpalania nagrań testowych i liczenia metryk do raportu (dokładność pól, rozpoznawania ruchów i wykrywania błędów).
└── tests/
    └── # Tutaj przechowywane są testy.
```