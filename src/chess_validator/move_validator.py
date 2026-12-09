import chess
from move_status_E import MoveStatus


class MoveValidator:
    def __init__(self, board: chess.Board):
        self.board = board

    def make_move(self, uci_str: str) -> tuple[MoveStatus, str]:
        """
        Sprawdza legalność ruchu w formacie UCI (np. 'e2e4').
        Jeśli ruch jest legalny -> wykonuje go na planszy i zwraca MoveStatus.OK.
        Jeśli nielegalny -> nie zmienia planszy i zwraca MoveStatus.ILLEGAL_MOVE z komunikatem.
        """
        # 1. Sprawdzenie czy napis w ogóle ma poprawny format
        try:
            move = chess.Move.from_uci(uci_str)
        except ValueError:
            return MoveStatus.INVALID_FORMAT, f"Błąd formatu ruchu: '{uci_str}'"

        # 2. Sprawdzenie czy ruch został wykonany w odpowieniej turze
        piece = self.board.piece_at(move.from_square)
        if piece is not None and piece.color != self.board.turn:
            kto = "białych" if self.board.turn == chess.WHITE else "czarnych"
            return (
                MoveStatus.ILLEGAL_MOVE,
                f"OSTRZEŻENIE: Ruch poza kolejnością '{uci_str}'! Teraz jest tura {kto}."
            )

        # 3. Sprawdzenie czy ruch jest zgodny z zasadami szachów i kolejką gracza
        if move not in self.board.legal_moves:
            return (
                MoveStatus.ILLEGAL_MOVE,
                f"OSTRZEŻENIE: Nielegalny ruch '{uci_str}'! Plansza nie została zaktualizowana."
            )


        san = self.board.san(move)
        self.board.push(move)

        return MoveStatus.OK, f"OK: Wykonano ruch {san} ({uci_str})"
