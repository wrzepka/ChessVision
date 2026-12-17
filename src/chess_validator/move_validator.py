import chess
import chess.pgn
from move_status_E import MoveStatus


class MoveValidator:

    def __init__(
      self,
      board: chess.Board,
      white_name: str = "Gracz A",
      black_name: str = "Gracz B",
    ):
        self.board = board
        self.game = chess.pgn.Game()
        self.game.headers["Event"] = "Monitorowanie partii szachowej"
        self.game.headers["White"] = white_name
        self.game.headers["Black"] = black_name
        self.node = self.game

    def make_move(self, uci_str: str) -> tuple[MoveStatus, str]:
        """Główna metoda: waliduje ruch, wykonuje go na planszy i zapisuje w PGN."""
        move = self._parse_move(uci_str)
        if move is None:
          return MoveStatus.INVALID_FORMAT, f"Błąd formatu ruchu: '{uci_str}'"

        if not self._is_correct_turn(move):
          kto = "białych" if self.board.turn == chess.WHITE else "czarnych"
          return (
              MoveStatus.ILLEGAL_MOVE,
              f"OSTRZEŻENIE: Ruch poza kolejnością '{uci_str}'! Teraz jest tura"
              f" {kto}.",
          )

        move = self._apply_default_promotion(move)

        if move not in self.board.legal_moves:
          return (
              MoveStatus.ILLEGAL_MOVE,
              f"OSTRZEŻENIE: Nielegalny ruch '{uci_str}'! Plansza nie została"
              " zaktualizowana.",
          )

        san = self._commit_move(move)
        extra = self._check_game_state()
        self.save_pgn()
        return MoveStatus.OK, f"OK: Wykonano ruch {san} ({move.uci()}){extra}"

    def _parse_move(self, uci_str: str) -> chess.Move | None:
        """Parsuje napis UCI (np. 'e2e4') do obiektu chess.Move."""
        try:
          return chess.Move.from_uci(uci_str)
        except ValueError:
          return None

    def _is_correct_turn(self, move: chess.Move) -> bool:
        """Sprawdza, czy na polu startowym stoi bierka gracza, który ma teraz ruch."""
        piece = self.board.piece_at(move.from_square)
        return piece is None or piece.color == self.board.turn

    def _apply_default_promotion(self, move: chess.Move) -> chess.Move:
        """Jeśli pion wchodzi na 1. lub 8. linię bez podanej figury, promuje go na hetmana."""
        piece = self.board.piece_at(move.from_square)
        is_pawn = piece is not None and piece.piece_type == chess.PAWN
        is_last_rank = chess.square_rank(move.to_square) in (0, 7)

        if is_pawn and is_last_rank and move.promotion is None:
          return chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)
        return move

    def _commit_move(self, move: chess.Move) -> str:
        """Zatwierdza ruch na planszy i dopisuje go do drzewa PGN, zwracając notację SAN."""
        san = self.board.san(move)
        self.board.push(move)
        self.node = self.node.add_variation(move)
        return san

    def _check_game_state(self) -> str:
        """Sprawdza zakończenie partii i aktualizuje nagłówek Result w PGN."""
        if self.board.is_checkmate():
          self.game.headers["Result"] = (
              "1-0" if self.board.turn == chess.BLACK else "0-1"
          )
          return " | SZACH-MAT!"
        if self.board.is_stalemate():
          self.game.headers["Result"] = "1/2-1/2"
          return " | PAT (Remis)"
        if self.board.is_insufficient_material():
          self.game.headers["Result"] = "1/2-1/2"
          return " | REMIS (brak materiału)"
        if self.board.can_claim_threefold_repetition():
          return " | Można ogłosić remis (trzykrotne powtórzenie)"
        if self.board.can_claim_fifty_moves():
          return " | Można ogłosić remis (reguła 50 posunięć)"
        if self.board.is_check():
          return " | SZACH!"
        return ""

    def get_pgn(self) -> str:
        """Zwraca aktualny zapis partii w formacie PGN."""
        return str(self.game)

    def save_pgn(self, filepath: str = "partia.pgn") -> None:
        """Zapisuje aktualny przebieg partii do pliku .pgn."""
        with open(filepath, "w", encoding="utf-8") as pgn_file:
            exporter = chess.pgn.FileExporter(pgn_file)
            self.game.accept(exporter)