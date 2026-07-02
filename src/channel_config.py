"""Channel metadata for current and future climate digital twin inputs.

This file does not change the preprocessing pipeline. It documents the current
three implemented channels and provides placeholders for future national data
sources such as INSAT and reanalysis products.
"""

CURRENT_CHANNELS = [
    {
        "index": 0,
        "name": "rainfall",
        "display_name": "Rainfall",
        "unit": "mm/day",
        "source": "IMD Gridded Rainfall",
        "implemented": True,
    },
    {
        "index": 1,
        "name": "max_temperature",
        "display_name": "Maximum Temperature",
        "unit": "deg C",
        "source": "IMD Maximum Temperature",
        "implemented": True,
    },
    {
        "index": 2,
        "name": "min_temperature",
        "display_name": "Minimum Temperature",
        "unit": "deg C",
        "source": "IMD Minimum Temperature",
        "implemented": True,
    },
]

FUTURE_CHANNELS = [
    {
        "name": "insat_lst",
        "display_name": "INSAT Land Surface Temperature",
        "unit": "deg C",
        "source": "MOSDAC 3RIMG_L2B_LST",
        "implemented": False,
    },
    {
        "name": "insat_rainfall",
        "display_name": "INSAT Rainfall",
        "unit": "mm/day",
        "source": "MOSDAC 3RIMG_L2B_IMC",
        "implemented": False,
    },
    {
        "name": "reanalysis_variables",
        "display_name": "Reanalysis Variables",
        "unit": "varies",
        "source": "Future reanalysis dataset integration",
        "implemented": False,
    },
]


def get_channel(index: int) -> dict:
    """Return metadata for an implemented channel by index."""
    for channel in CURRENT_CHANNELS:
        if channel["index"] == index:
            return channel
    raise IndexError(f"No implemented channel configured at index {index}.")


def implemented_channel_count() -> int:
    """Return the number of currently implemented model input channels."""
    return len(CURRENT_CHANNELS)