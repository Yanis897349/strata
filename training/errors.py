"""The CLI may display only developer-written messages without record details."""

from typing import LiteralString


class PipelineError(ValueError):
    def __init__(self, message: LiteralString) -> None:
        super().__init__(message)
