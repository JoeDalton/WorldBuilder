"""
The few OpenGL calls the sensors make themselves, through ctypes (no
PyOpenGL): timestamp queries and an integer query.

They must run while Panda's OpenGL context is current: inside a display
region's draw callback (:mod:`~world_builder.perf.gpu_timer`).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import sys
from dataclasses import dataclass
from typing import Any

LOGGER = logging.getLogger(__name__)

GL_TIMESTAMP = 0x8E28
GL_QUERY_RESULT = 0x8866
GL_QUERY_RESULT_AVAILABLE = 0x8867
#: GL_NVX_gpu_memory_info: total and currently free video memory, KB.
GL_GPU_MEMORY_TOTAL_AVAILABLE_MEMORY_NVX = 0x9048
GL_GPU_MEMORY_CURRENT_AVAILABLE_VIDMEM_NVX = 0x9049
GL_NO_ERROR = 0


@dataclass(frozen=True)
class GL:
    """The OpenGL entry points the sensors use."""

    gen_queries: Any
    delete_queries: Any
    query_counter: Any
    get_query_object_ui64v: Any
    get_integerv: Any
    get_error: Any


def _library_and_loader() -> tuple[Any, Any]:
    """:returns: the OpenGL library and its extension-function loader
    (name -> address, or None)"""
    if sys.platform == "win32":
        library = ctypes.WinDLL("opengl32")
        get = library.wglGetProcAddress
        get.restype = ctypes.c_void_p
        get.argtypes = [ctypes.c_char_p]
        return library, get
    if sys.platform == "darwin":
        library = ctypes.CDLL(ctypes.util.find_library("OpenGL"))
        return library, None
    library = ctypes.CDLL(ctypes.util.find_library("GL") or "libGL.so.1")
    get = library.glXGetProcAddressARB
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.c_char_p]
    return library, get


def load() -> GL | None:
    """:returns: the entry points; None where they cannot be had (logged)"""
    try:
        library, get = _library_and_loader()
    except (OSError, AttributeError, TypeError) as error:
        LOGGER.warning(f"no OpenGL library for the GPU timer: {error}")
        return None

    def function(name: str, restype: Any, *argtypes: Any) -> Any:
        prototype = ctypes.CFUNCTYPE(restype, *argtypes)
        address = get(name.encode()) if get is not None else None
        if address:
            return prototype(address)
        return prototype((name, library))  # exported (GL 1.1, macOS)

    uint_p = ctypes.POINTER(ctypes.c_uint)
    try:
        return GL(
            gen_queries=function("glGenQueries", None, ctypes.c_int, uint_p),
            delete_queries=function("glDeleteQueries", None, ctypes.c_int, uint_p),
            query_counter=function(
                "glQueryCounter", None, ctypes.c_uint, ctypes.c_uint
            ),
            get_query_object_ui64v=function(
                "glGetQueryObjectui64v",
                None,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_uint64),
            ),
            get_integerv=function(
                "glGetIntegerv", None, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)
            ),
            get_error=function("glGetError", ctypes.c_uint),
        )
    except (AttributeError, OSError) as error:
        LOGGER.warning(f"no OpenGL timer queries: {error}")
        return None


def video_memory_kb(gl: GL) -> tuple[int, int] | None:
    """:returns: (total, free) video memory in KB, from NVIDIA's
    ``GL_NVX_gpu_memory_info``; None elsewhere. Call with the context
    current."""
    gl.get_error()  # clear an earlier error
    total, free = ctypes.c_int(0), ctypes.c_int(0)
    gl.get_integerv(GL_GPU_MEMORY_TOTAL_AVAILABLE_MEMORY_NVX, ctypes.byref(total))
    gl.get_integerv(GL_GPU_MEMORY_CURRENT_AVAILABLE_VIDMEM_NVX, ctypes.byref(free))
    if gl.get_error() != GL_NO_ERROR or total.value <= 0:
        return None
    return total.value, free.value
