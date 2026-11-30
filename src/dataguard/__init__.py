"""DataGuard: catch silent data-pipeline bugs while your model trains.

Wrap a data loader with :func:`watch` and DataGuard inspects real batches as they flow,
reporting problems as :class:`Finding` objects collected by a :class:`Session`.
"""

from dataguard._api import watch
from dataguard.core.finding import Finding
from dataguard.core.session import Session, configure

__version__ = "0.0.1"

__all__ = ["Finding", "Session", "__version__", "configure", "watch"]
