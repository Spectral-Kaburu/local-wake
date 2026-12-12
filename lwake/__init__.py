__all__ = ["record", "compare", "listen"]


def __getattr__(name: str):
    if name == "record":
        from .record import record
        globals()["record"] = record
        return record
    if name == "compare":
        from .compare import compare
        globals()["compare"] = compare
        return compare
    if name == "listen":
        from .listen import listen
        globals()["listen"] = listen
        return listen
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
