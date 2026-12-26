"""EntropyCast: calibrated multivariate entropy forecasting for DDoS alarms."""

__version__ = "0.2.0"

from .config import ExperimentConfig, load_config

__all__ = ["ExperimentConfig", "load_config", "__version__"]
