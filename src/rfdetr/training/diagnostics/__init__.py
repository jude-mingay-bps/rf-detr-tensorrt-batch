# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Per-epoch training diagnostics: metrics for raw and EMA weights, prediction dumps, training and data statistics.

See :class:`rfdetr.diagnostics_config.DiagnosticsConfig` for the switches and
:class:`rfdetr.training.diagnostics.callback.DiagnosticsCallback` for the entry point.
"""

from rfdetr.training.diagnostics.callback import DiagnosticsCallback

__all__ = ["DiagnosticsCallback"]
