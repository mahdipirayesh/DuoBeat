"""Folders of the project. Set DUOBEAT_HOME to keep data, runs and results somewhere else."""
import os
from pathlib import Path

HOME = Path(os.environ.get('DUOBEAT_HOME', Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get('DUOBEAT_DATA', HOME / 'data'))      # raw datasets
CACHE = HOME / 'cache'                                          # prepared recordings
RUNS = HOME / 'runs'                                            # networks you train yourself
MODELS = HOME / 'models'                                        # released networks
RESULTS = HOME / 'results'
REFERENCE = Path(__file__).resolve().parents[2] / 'data' / 'galaxyppg_reference'
DEFAULT_MODEL = Path(__file__).resolve().parent / 'weights' / 'duobeat.pt'
