from .health import router as health_router
from .directors import router as directors_router
from .meetings import router as meetings_router
from .glossary import router as glossary_router

__all__ = ["health_router", "directors_router", "meetings_router", "glossary_router"]
