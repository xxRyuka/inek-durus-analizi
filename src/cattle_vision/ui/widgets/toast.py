"""Köşede kendiliğinden kaybolan bildirim (Toast) bileşeni."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QWidget

_STYLES: dict[str, tuple[str, str, str]] = {
    # level -> (bg, border, text)
    "success": ("#0D2E25", "#10B981", "#A7F3D0"),
    "info": ("#13233C", "#3B82F6", "#BFDBFE"),
    "warning": ("#33250D", "#F59E0B", "#FDE68A"),
    "error": ("#3A151E", "#EF4444", "#FECACA"),
}


class ToastBanner(QFrame):
    """Ana pencere sağ alt köşesinde kaybolan hafif kullanıcı bildirimi."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("ToastBanner")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setVisible(False)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(8)
        self._label = QLabel("")
        self._label.setWordWrap(True)
        lay.addWidget(self._label)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_message(self, message: str, level: str = "success", duration_ms: int = 3200) -> None:
        bg, border, text_color = _STYLES.get(level, _STYLES["info"])
        self.setStyleSheet(
            f"QFrame#ToastBanner {{ background-color: {bg}; border: 1px solid {border}; border-radius: 9px; }}"
            f"QLabel {{ color: {text_color}; font-weight: 600; font-size: 12px; background: transparent; border: none; }}"
        )
        self._label.setText(message)
        self.adjustSize()
        max_w = min(460, max(240, self.parentWidget().width() - 48)) if self.parentWidget() else 420
        self.setMaximumWidth(max_w)
        self.adjustSize()
        self.reposition()
        self.raise_()
        self.show()
        self._timer.start(max(1200, duration_ms))

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        margin_x = 22
        margin_y = 22
        x = max(margin_x, parent.width() - self.width() - margin_x)
        y = max(margin_y, parent.height() - self.height() - margin_y)
        self.move(x, y)
