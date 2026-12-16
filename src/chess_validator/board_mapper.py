import chess
import numpy as np
from board_orientation_E import BoardOrientation

class BoardMapper:
    def __init__(self, initial_matrix: np.ndarray):
        """
        Przyjmuje początkową macierz 8x8 z kamery (1 = białe, -1 = czarne, 0 = puste).
        Wykrywa jedną z 4 orientacji planszy.
        """
        self.board = chess.Board()
        self.orientation = self._detect_orientation(initial_matrix)

    def _detect_orientation(self, matrix: np.ndarray) -> BoardOrientation:
        """Wykrywa położenie białych (1) i czarnych (-1) na krawędziach macierzy 8x8."""
        top_sum = np.sum(matrix[0:2, :])
        bottom_sum = np.sum(matrix[6:8, :])
        left_sum = np.sum(matrix[:, 0:2])
        right_sum = np.sum(matrix[:, 6:8])

        if bottom_sum > 0 and top_sum < 0:
          return BoardOrientation.NORMAL
        elif top_sum > 0 and bottom_sum < 0:
          return BoardOrientation.FLIPPED
        elif right_sum > 0 and left_sum < 0:
          return BoardOrientation.WHITE_RIGHT
        elif left_sum > 0 and right_sum < 0:
          return BoardOrientation.WHITE_LEFT
        else:
          raise ValueError("Nie rozpoznano pozycji startowej w żadnej orientacji")

    def get_piece_matrix(self) -> np.ndarray:
        """Zwraca macierz 8x8 figur dopasowaną do orientacji z kamery."""
        matrix = np.full((8, 8), ".", dtype="<U1")

        for square, piece in self.board.piece_map().items():
          row = 7 - chess.square_rank(square)
          col = chess.square_file(square)
          matrix[row, col] = piece.symbol()

        if self.orientation != BoardOrientation.NORMAL:
          matrix = np.rot90(matrix, k=self.orientation.value)

        return matrix

    def translate_move(self, uci_str: str) -> str:
        """
        Tłumaczy ruch z układu kamery na prawdziwy układ szachownicy (a1-h8).

        Działa dla wszystkich 4 orientacji poprzez obrót mapy indeksów pól.
        """
        if self.orientation == BoardOrientation.NORMAL:
            return uci_str

        try:
            move = chess.Move.from_uci(uci_str)
        except ValueError:
            return uci_str

        # Standardowa mapa pól (0..63), gdzie wiersz 0 to linia 8 (a8=56 .. h8=63),
        # a wiersz 7 to linia 1 (a1=0 .. h1=7)
        standard_squares = np.array(
            [[chess.square(col, 7 - row) for col in range(8)] for row in range(8)]
        )

        # Obracamy mapę tak samo jak obraz z kamery
        cam_squares = np.rot90(standard_squares, k=self.orientation.value)

        # Współrzędne (row, col) pól z perspektywy kamery
        from_r, from_c = 7 - chess.square_rank(move.from_square), chess.square_file(
            move.from_square
        )
        to_r, to_c = 7 - chess.square_rank(move.to_square), chess.square_file(
            move.to_square
        )

        real_from = int(cam_squares[from_r, from_c])
        real_to = int(cam_squares[to_r, to_c])

        translated_move = chess.Move(real_from, real_to, promotion=move.promotion)
        return translated_move.uci()

