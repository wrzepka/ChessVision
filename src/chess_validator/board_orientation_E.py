from enum import Enum


class BoardOrientation(Enum):
    NORMAL = 0  # Białe na dole, czarne na górze
    WHITE_RIGHT = 1  # Białe po prawej, czarne po lewej
    FLIPPED = 2  # Białe na górze, czarne na dole
    WHITE_LEFT = 3  # Białe po lewej, czarne po prawej
