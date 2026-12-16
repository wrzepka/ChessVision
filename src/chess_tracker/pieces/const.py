from enum import Enum

BOARD_SIZE = 8

DEFAULT_CENTER_RATIO: float = 0.8
DEFAULT_VERTICAL_SHIFT_RATIO: float = 0.0
DEFAULT_MARGIN_RATIO: float = 0.2

DEFAULT_OCC_DISTANCE_PERCENTILE: float = 80.0
DEFAULT_OCC_FALLBACK_THRESHOLD: float = 0.15
EMPTY_HIGH_PERCENTILE: float = 95.0
OCCUPANCY_LOW_PERCENTILE: float = 10.0

DEFAULT_COLOR_FALLBACK_THRESHOLD: float = 128.0


class CellState(Enum):
    """
    Represents the state of a cell in a chess board
    """
    EMPTY = 0
    WHITE = 1
    BLACK = 2


class CellColor(Enum):
    """Represents color of the cell."""
    LIGHT = 0
    DARK = 1

    @classmethod
    def get_color_based_on_cell(cls, row: int, col: int) -> "CellColor":
        """Gets CellColor value based on localization of the cell.

        Arguments:
            row: row of the cell.
            col: column of the cell.

        Returns:
            CellColor value.
        """
        return cls.LIGHT if (row + col) % 2 == 0 else cls.DARK
