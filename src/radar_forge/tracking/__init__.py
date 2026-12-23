"""Multi-target tracking in which every track is a row of one batched bank.

``motion`` holds the state layouts and motion models; ``measurement`` the measurement models;
``bank`` the track bank; ``filters`` the one Gaussian filter (KF, EKF, UKF) over it; ``imm`` the
interacting multiple model; ``association`` gating, assignment, JPDA and Murty's k best;
``initiation`` the initiators; ``lifecycle`` M-of-N and existence; ``tracker`` the scan loop,
and ``filter_steps`` the filter's steps it runs over a bank each scan;
``hypotheses`` track-oriented MHT; ``extension`` one scan's cluster, rank and branch, and
``global_hypotheses`` the global hypotheses as pairs, which MHT and PMBM share; ``pmbm`` the
PMBM tracker; ``metrics`` NEES, RMSE and GOSPA;
``clutter_map`` the clutter density learnt from plots. A scenario's tracker is built from
its ``[tracking]`` table outside the package, by :mod:`radar_forge.scenario_tracker`; the scene
and its plots are simulated by :mod:`radar_forge.trajectory` and
:mod:`radar_forge.plot_simulator`.
"""

from radar_forge.tracking import (
    association,
    bank,
    clutter_map,
    extension,
    filter_steps,
    filters,
    global_hypotheses,
    hypotheses,
    imm,
    initiation,
    lifecycle,
    measurement,
    metrics,
    motion,
    pmbm,
    tracker,
)
from radar_forge.tracking.tracker import Scan, Tracker

__all__ = [
    "Scan",
    "Tracker",
    "association",
    "bank",
    "clutter_map",
    "extension",
    "filter_steps",
    "filters",
    "global_hypotheses",
    "hypotheses",
    "imm",
    "initiation",
    "lifecycle",
    "measurement",
    "metrics",
    "motion",
    "pmbm",
    "tracker",
]
