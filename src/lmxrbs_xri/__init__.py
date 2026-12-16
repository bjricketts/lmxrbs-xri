"""X-ray binaries for an X-ray interferometer: GRS 1915+105 and Cyg X-2 with xrimodel and
XRISALIS, around the orbit and in time (the donor's reflection echo). The paper uses the
generic, rounded versions of the two in :mod:`.models`."""

from .models import BH_MODEL, MODELS, NS_MODEL
from .targets import CYGX2, GRS1915, TARGETS, Target, Variability

__all__ = ["BH_MODEL", "CYGX2", "GRS1915", "MODELS", "NS_MODEL", "TARGETS", "Target",
           "Variability"]
