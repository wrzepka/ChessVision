import chess
import numpy as np
from board_orientation_E import BoardOrientation

class BoardMapper:
    def __init__(self, initial_matrix: np.ndarray):
        """
        Przyjmuje początkową macierz 8x8 z kamery (1 = białe, -1 = czarne, 0 = puste).
        Wykrywa, czy plansza jest normalnie (białe na dole), czy do góry nogami (białe na górze).
        """
        self.board = chess.Board()
        self.orientation = self._detect_orientation(initial_matrix)

    def _detect_orientation(self, matrix: np.ndarray) -> BoardOrientation:
        """
        Zwraca BoardOrientation.NORMAL, jeśli białe (1) są na dole (wiersze 6 i 7).
        Zwraca BoardOrientation.FLIPPED, jeśli białe (1) są na górze (wiersze 0 i 1).
        """
        top_sum = np.sum(matrix[0:2, :])
        bottom_sum = np.sum(matrix[6:8, :])

        if bottom_sum > 0 and top_sum < 0:
            return BoardOrientation.NORMAL
        elif top_sum > 0 and bottom_sum < 0:
            return BoardOrientation.FLIPPED
        else:
            raise ValueError("Nie rozpoznano pozycji startowej")

    def get_piece_matrix(self) -> np.ndarray:
        """
        Zwraca macierz 8x8 konkretnych figur dopasowaną do orientacji z kamery
        (jeśli kamera ma białe na górze, to białe figury też będą na górze).
        """
        matrix = np.full((8, 8), ".", dtype="<U1")

        for square, piece in self.board.piece_map().items():
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)
            matrix[row, col] = piece.symbol()

        if self.orientation == BoardOrientation.FLIPPED:
            matrix = np.rot90(matrix, 2)

        return matrix

    def translate_move(self, uci_str: str) -> str:
        """
        Tłumaczy ruch z układu kamery na prawdziwy układ szachownicy.
        Jeśli orientation == NORMAL -> zwraca ruch bez zmian.
        Jeśli orientation == FLIPPED -> obraca współrzędne o 180°.
        """
        if self.orientation == BoardOrientation.NORMAL:
            return uci_str

        try:
            move = chess.Move.from_uci(uci_str)
        except ValueError:
            return uci_str

        real_from = 63 - move.from_square
        real_to = 63 - move.to_square

        translated_move = chess.Move(real_from, real_to, promotion=move.promotion)
        return translated_move.uci()


if __name__ == "__main__":
    normal_cam = np.array([
        [-1, -1, -1, -1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1],
        [ 0,  0,  0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0,  0,  0],
        [ 1,  1,  1,  1,  1,  1,  1,  1],
        [ 1,  1,  1,  1,  1,  1,  1,  1],
    ], dtype=np.int8)

    mapper_a = BoardMapper(normal_cam)
    print("Przypadek A:", mapper_a.orientation)
    print(mapper_a.get_piece_matrix())

    flipped_cam = np.rot90(normal_cam, 2)
    mapper_b = BoardMapper(flipped_cam)
    print("\nPrzypadek B:", mapper_b.orientation)
    print(mapper_b.get_piece_matrix())
