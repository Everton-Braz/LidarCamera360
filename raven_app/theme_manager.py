"""Centralized theme and global styling management for Fluent UI."""
from __future__ import annotations

from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication
from qfluentwidgets import setTheme, Theme, isDarkTheme, qconfig
from raven_app.config import load_config


def build_theme_palette(dark: bool | None = None) -> QPalette:
    """Build a QPalette matching the current dark/light Fluent theme."""
    use_dark = isDarkTheme() if dark is None else bool(dark)
    palette = QPalette()
    if use_dark:
        bg = QColor("#202020")
        base = QColor("#2b2b2b")
        alt = QColor("#262626")
        btn = QColor("#2d2d2d")
        fg = QColor("#ffffff")
        disabled_fg = QColor("#8a8a8a")
        highlight = QColor("#00a6b8")
    else:
        bg = QColor("#f9f9f9")
        base = QColor("#ffffff")
        alt = QColor("#f3f3f3")
        btn = QColor("#f0f0f0")
        fg = QColor("#1a1a1a")
        disabled_fg = QColor("#7a7a7a")
        highlight = QColor("#0094a3")

    palette.setColor(QPalette.ColorRole.Window, bg)
    palette.setColor(QPalette.ColorRole.WindowText, fg)
    palette.setColor(QPalette.ColorRole.Base, base)
    palette.setColor(QPalette.ColorRole.AlternateBase, alt)
    palette.setColor(QPalette.ColorRole.ToolTipBase, base)
    palette.setColor(QPalette.ColorRole.ToolTipText, fg)
    palette.setColor(QPalette.ColorRole.Text, fg)
    palette.setColor(QPalette.ColorRole.Button, btn)
    palette.setColor(QPalette.ColorRole.ButtonText, fg)
    palette.setColor(QPalette.ColorRole.BrightText, fg)
    palette.setColor(QPalette.ColorRole.Highlight, highlight)
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, disabled_fg)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, disabled_fg)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, disabled_fg)
    return palette


def update_global_theme_stylesheet():
    """Synchronize QApplication palette with the current dark/light Fluent theme.

    Uses QApplication.setPalette() instead of QApplication.setStyleSheet() to avoid
    PyQt6/qfluentwidgets stylesheet repolish access violations (0xC0000005) on Windows
    when switching themes at runtime or opening/closing multiple windows.
    """
    app = QApplication.instance()
    if app is None or app.closingDown():
        return
    app.setPalette(build_theme_palette())


def apply_app_theme(theme_pref: str | None = None):
    """Apply theme from preference string ('dark', 'light', 'auto') and synchronize global palette."""
    if theme_pref is None:
        theme_pref = load_config().get("theme", "dark").lower()
    else:
        theme_pref = str(theme_pref).lower()

    if theme_pref == "light":
        setTheme(Theme.LIGHT)
    elif theme_pref == "auto":
        setTheme(Theme.AUTO)
    else:
        setTheme(Theme.DARK)

    update_global_theme_stylesheet()


# Hook into QFluentWidgets qconfig.themeChangedFinished
qconfig.themeChangedFinished.connect(lambda *_: update_global_theme_stylesheet())
