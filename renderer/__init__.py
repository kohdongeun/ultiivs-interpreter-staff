"""Talking-avatar renderer for the interpreter characters (OBS virtual camera output)."""

from .engine import AvatarEngine, VirtualCameraSink, render_to_file

__all__ = ["AvatarEngine", "VirtualCameraSink", "render_to_file"]
