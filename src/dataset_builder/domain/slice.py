from dataclasses import dataclass, field

from dataset_builder.domain.models import Word


@dataclass
class Slice:
    """A span of lesson audio and the words spoken in it; silence slices have no words."""
    start: float
    end: float
    words: list[Word] = field(default_factory=list)
    is_silence: bool = False

    @property
    def duration(self) -> float:
        return self.end - self.start
