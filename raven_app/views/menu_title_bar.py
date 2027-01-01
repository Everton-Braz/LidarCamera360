"""Fluent window title bar with an integrated traditional top menu ribbon."""
from __future__ import annotations

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtWidgets import QHBoxLayout, QWidget
from qfluentwidgets import (
    FluentTitleBar,
    MenuAnimationType,
    RoundMenu,
    TransparentPushButton,
)


class MenuFluentTitleBar(FluentTitleBar):
    """FluentTitleBar extended with compact top-level menu buttons (File, Project, View, Tools, Help)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.menu_buttons: dict[str, TransparentPushButton] = {}
        self.menus: dict[str, RoundMenu] = {}

        self.menu_bar_widget = QWidget(self)
        self.menu_bar_widget.setObjectName("TitleMenuBar")
        self.menu_bar_layout = QHBoxLayout(self.menu_bar_widget)
        self.menu_bar_layout.setContentsMargins(6, 0, 10, 0)
        self.menu_bar_layout.setSpacing(2)

        # Insert right after the window icon (index 1) and before the window title label.
        self.hBoxLayout.insertWidget(
            1,
            self.menu_bar_widget,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        self.titleLabel.setContentsMargins(6, 0, 12, 0)

    def _isDragRegion(self, pos):
        if hasattr(self, "menu_bar_widget") and self.menu_bar_widget.isVisible():
            if self.menu_bar_widget.geometry().contains(pos):
                return False
        return super()._isDragRegion(pos)

    def add_menu(self, key: str, text: str, menu: RoundMenu) -> TransparentPushButton:
        """Register or replace a top-level dropdown menu button in the title bar."""
        if key in self.menu_buttons:
            button = self.menu_buttons[key]
            button.setText(text)
        else:
            button = TransparentPushButton(text, self.menu_bar_widget)
            button.setObjectName(f"MenuButton_{key}")
            button.setFixedHeight(30)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _checked=False, k=key: self._show_menu(k))
            self.menu_buttons[key] = button
            self.menu_bar_layout.addWidget(button)
        self.menus[key] = menu
        return button

    def set_menu_text(self, key: str, text: str) -> None:
        button = self.menu_buttons.get(key)
        if button is not None:
            button.setText(text)
            button.adjustSize()
            self.menu_bar_widget.updateGeometry()
            self.updateGeometry()

    def _show_menu(self, key: str) -> None:
        button = self.menu_buttons.get(key)
        menu = self.menus.get(key)
        if button is None or menu is None:
            return
        pos = button.mapToGlobal(QPoint(0, button.height() + 2))
        menu.exec(pos, ani=True, aniType=MenuAnimationType.DROP_DOWN)
