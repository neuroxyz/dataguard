"""DataGuard: catch silent data-pipeline bugs while your model trains.

Wrap a data loader with :func:`watch` and DataGuard inspects real batches as they flow,
reporting problems as :class:`Finding` objects collected by a :class:`Session`.
"""

from dataguard._api import explain, watch
from dataguard.core.finding import Finding
from dataguard.core.report import DataGuardError
from dataguard.core.sampler import SamplingPolicy
from dataguard.core.session import Session, configure, get_session

__version__ = "0.1.0rc1"

__all__ = [
    "DataGuardError",
    "Finding",
    "SamplingPolicy",
    "Session",
    "__version__",
    "configure",
    "explain",
    "get_session",
    "watch",
]
