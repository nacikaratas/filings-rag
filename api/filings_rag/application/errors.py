class AppError(Exception):
    """Base class for errors the HTTP layer maps to 4xx responses."""

    status = 400


class InvalidDocument(AppError):
    status = 422


class NotFound(AppError):
    status = 404


class EmbeddingMismatch(AppError):
    """The corpus was embedded with a different model than the one configured now: re-embed before searching."""

    status = 409


class Conflict(AppError):
    status = 409
