"""
src/__init__.py
Expose the key public functions from each module
so they can be imported directly from the `src` package.
"""

from .data_generator    import generate_climate_dataset, generate_multi_city_dataset
from .data_preprocessor import preprocess
from .eda_analysis       import run_eda
from .trend_analysis     import run_trend_analysis
from .anomaly_detection  import run_anomaly_detection
from .forecasting        import run_forecasting
from .insights_reporter  import run_reporting

__all__ = [
    "generate_climate_dataset",
    "generate_multi_city_dataset",
    "preprocess",
    "run_eda",
    "run_trend_analysis",
    "run_anomaly_detection",
    "run_forecasting",
    "run_reporting",
]
