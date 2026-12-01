"""Build the optional C++ kernels without a separate CMake installation."""

import os

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup


extensions = []
build = os.environ.get("BME307_BUILD_NATIVE", "auto")
if build not in {"0", "1", "auto"}:
    raise ValueError("BME307_BUILD_NATIVE must be 0, 1, or auto")
if build != "0":
    extensions.append(
        Pybind11Extension(
            "resolution._native",
            ["cpp/solver.cpp"],
            cxx_std=17,
            extra_compile_args=["/O2"] if os.name == "nt" else ["-O3"],
            optional=build == "auto",
        )
    )

setup(ext_modules=extensions)
