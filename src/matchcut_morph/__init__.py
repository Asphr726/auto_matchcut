"""Person-to-person match-cut transitions.

Use PersonEdit, render_transition (frames), or render_film (complete film).
"""
__version__ = "0.2.0"
__all__ = ["PersonEdit", "render_transition", "render_film"]


def __getattr__(name):
    # Keep importing the package light until a rendering API is requested.
    if name == "PersonEdit":
        from .person.config import PersonEdit
        return PersonEdit
    if name == "render_transition":
        from .person.render import render_transition
        return render_transition
    if name == "render_film":
        from .person.pipeline import render_film
        return render_film
    raise AttributeError(name)
