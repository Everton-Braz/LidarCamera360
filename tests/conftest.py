"""Shared pytest configuration for LidarCamera360.

Ensures Qt always initializes in headless offscreen mode across the whole test
process and disables Windows DWM/Mica/FramelessWindow API calls against fake
offscreen HWNDs so multiple RavenMainWindow instances can be created and
destroyed safely in a single pytest process. Native rendering and OpenGL are
exercised by `gui --smoke-test` (subprocess) and `tools/qa_gui_runner.py`.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_SESSION_QAPP = None


def pytest_configure(config):
    global _SESSION_QAPP
    if sys.platform != "win32":
        return
    if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
        return
    try:
        from PyQt6.QtWidgets import QApplication, QWidget
        from qframelesswindow.windows import WindowsFramelessWindow
        from qframelesswindow.windows.window_effect import WindowsWindowEffect

        # Keep one QApplication alive for the whole pytest session so no test can
        # accidentally create and garbage-collect a temporary QApplication.
        if _SESSION_QAPP is None:
            _SESSION_QAPP = QApplication.instance() or QApplication([])

        def _noop(self, *args, **kwargs):
            return None

        for name in (
            "addWindowAnimation",
            "removeWindowAnimation",
            "addShadowEffect",
            "setMicaEffect",
            "setAcrylicEffect",
            "setAeroEffect",
            "removeBackgroundEffect",
            "disableBlurBehindWindow",
            "enableBlurBehindWindow",
        ):
            if hasattr(WindowsWindowEffect, name):
                setattr(WindowsWindowEffect, name, _noop)

        def _safe_event(self, e):
            return QWidget.event(self, e)

        def _safe_native_event(self, eventType, message):
            return False, 0

        WindowsFramelessWindow.event = _safe_event
        WindowsFramelessWindow.nativeEvent = _safe_native_event
        WindowsFramelessWindow.refreshBackgroundBlurEffect = _noop
    except Exception:
        pass

    # Patch qfluentwidgets styleSheetManager to avoid strong lambda capture of
    # QWidget inside widget.destroyed (which triggers C++ access violations when
    # Python GC collects destroyed widgets during pytest / multi-window runs).
    try:
        import weakref
        from PyQt6 import sip
        from qfluentwidgets.common import style_sheet as qss

        mgr = qss.styleSheetManager
        _orig_deregister = mgr.deregister
        _orig_register = mgr.register

        def _safe_deregister(widget):
            if widget is None:
                return
            try:
                if sip.isdeleted(widget):
                    return
                if widget in mgr.widgets:
                    mgr.widgets.pop(widget, None)
            except Exception:
                return

        def _safe_register(source, widget, reset=True):
            if isinstance(source, str):
                source = qss.StyleSheetFile(source)
            if widget not in mgr.widgets:
                # Avoid connecting widget.destroyed in headless pytest: _prune_deleted_qfluent_widgets
                # cleans WeakKeyDictionary entries after each test without triggering PyQt6 GC crashes.
                widget.installEventFilter(qss.CustomStyleSheetWatcher(widget))
                widget.installEventFilter(qss.DirtyStyleSheetWatcher(widget))
                mgr.widgets[widget] = qss.StyleSheetCompose([source, qss.CustomStyleSheet(widget)])
            if not reset:
                mgr.source(widget).add(source)
            else:
                mgr.widgets[widget] = qss.StyleSheetCompose([source, qss.CustomStyleSheet(widget)])

        mgr.deregister = _safe_deregister
        mgr.register = _safe_register
    except Exception:
        pass


import pytest


@pytest.fixture(autouse=True)
def _prune_deleted_qfluent_widgets():
    """Remove destroyed Qt widgets from qfluentwidgets styleSheetManager after each test."""
    yield
    try:
        from PyQt6 import sip
        from qfluentwidgets.common.style_sheet import styleSheetManager

        widgets = getattr(styleSheetManager, "widgets", None)
        if widgets is None or not hasattr(widgets, "data"):
            return
        for ref in list(widgets.data.keys()):
            try:
                obj = ref()
                if obj is None or sip.isdeleted(obj):
                    widgets.data.pop(ref, None)
            except Exception:
                widgets.data.pop(ref, None)
    except Exception:
        pass
