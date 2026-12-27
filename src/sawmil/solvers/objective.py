from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger("solvers.objective")


@dataclass
class Objective:
    """Container for quadratic/linear objective parts."""

    quadratic: float
    linear: float

    @property
    def objective(self) -> float:
        """
        Return the overall objective value.
        """
        return self.quadratic + self.linear