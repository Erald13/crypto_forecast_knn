"""Progress messages from the worker thread. Does nothing until a listener is set."""

prefix = ""          # ticker being worked on
stage = ""           # which forest is being trained
_listener = None


def set_listener(listener):
    global _listener
    _listener = listener


def report(text):
    if _listener is not None:
        _listener(f"{prefix}: {text}" if prefix else text)