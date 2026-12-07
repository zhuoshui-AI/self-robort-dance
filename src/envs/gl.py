"""MuJoCo 渲染后端选择：有显示器用窗口，无显示器用 egl / osmesa 离屏渲染。

mujoco 在 import 时读取 MUJOCO_GL，因此必须在 import gymnasium / mujoco
之前调用 setup_headless_gl()。
"""

from __future__ import annotations

import ctypes.util
import os


def has_display() -> bool:
    """判断当前环境是否有可用的图形显示。"""
    if os.name == "nt":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _lib_available(name: str) -> bool:
    try:
        return ctypes.util.find_library(name) is not None
    except Exception:  # noqa: BLE001
        return False


def setup_headless_gl(gl: str = "auto") -> str:
    """在导入 mujoco 前设置离屏渲染后端，返回本次使用的后端名。

    无显示器时必须用 egl / osmesa，否则 MuJoCo 会因缺少 X11 / 没有 GL 上下文而崩溃。
    """
    if os.name == "nt":
        return "wgl"
    if gl == "auto":
        if has_display():
            gl = "glfw"
        elif _lib_available("EGL"):
            gl = "egl"
        elif _lib_available("OSMesa"):
            gl = "osmesa"
        else:
            # 两个都没有，先按 osmesa 试一次，失败时给出安装提示
            gl = "osmesa"
    if gl in ("egl", "osmesa"):
        os.environ["MUJOCO_GL"] = gl
        os.environ.setdefault("PYOPENGL_PLATFORM", gl)
    return gl
