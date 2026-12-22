"""Which driver drives: "classic" (driver/driver.py, the default) or "simple" (driver/simple/)."""

from __future__ import annotations

from typing import Optional, Union

from driver.driver import Driver
from driver.params import Params
from driver.simple.driver import SimpleDriver

DRIVER_NAMES = ("classic", "simple")


def make_driver(name: str, params: Params, camera: Optional[str] = None) -> Union[Driver, SimpleDriver]:
    if name == "classic":
        return Driver(params, camera)
    if name == "simple":
        return SimpleDriver(params, camera)
    raise ValueError(f"unknown driver {name!r}: choose one of {', '.join(DRIVER_NAMES)}")
