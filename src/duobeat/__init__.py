"""DuoBeat: heart rate from wrist PPG and movement, with a calibrated confidence."""
from .estimator import DuoBeat, Estimate

__all__ = ['DuoBeat', 'Estimate']
__version__ = '1.0.0'
