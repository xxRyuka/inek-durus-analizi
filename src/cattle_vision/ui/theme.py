"""CattleVision PySide6 tasarım sistemi ve QSS tema tanımları."""

from __future__ import annotations

COLORS = {
    "bg_app": "#0B1220",
    "bg_sidebar": "#0F172A",
    "bg_card": "#152033",
    "bg_card_alt": "#1B2940",
    "bg_input": "#0E1726",
    "border": "#26354D",
    "border_focus": "#10B981",
    "text": "#F1F5F9",
    "text_muted": "#94A3B8",
    "text_dim": "#64748B",
    "primary": "#10B981",
    "primary_hover": "#059669",
    "primary_pressed": "#047857",
    "standing": "#10B981",
    "lying": "#3B82F6",
    "uncertain": "#F59E0B",
    "danger": "#EF4444",
    "danger_hover": "#DC2626",
}


def build_stylesheet() -> str:
    c = COLORS
    return f"""
    QMainWindow, QWidget {{
        background-color: {c['bg_app']};
        color: {c['text']};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
    }}

    QLabel, QCheckBox {{
        background-color: transparent;
    }}

    QFrame#Sidebar {{
        background-color: {c['bg_sidebar']};
        border-right: 1px solid {c['border']};
    }}

    QFrame#Card, QFrame#InspectorCard {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: 10px;
    }}

    QFrame#KpiCard {{
        background-color: {c['bg_card_alt']};
        border: 1px solid {c['border']};
        border-radius: 10px;
    }}

    QLabel#AppTitle {{
        font-size: 18px;
        font-weight: 700;
        color: {c['text']};
        background: transparent;
    }}

    QLabel#AppSubtitle {{
        font-size: 11px;
        color: {c['text_muted']};
        background: transparent;
    }}

    QLabel#PageTitle {{
        font-size: 20px;
        font-weight: 700;
        color: {c['text']};
        background: transparent;
    }}

    QLabel#SectionTitle {{
        font-size: 13px;
        font-weight: 700;
        color: {c['text']};
        background: transparent;
    }}

    QLabel#MutedLabel {{
        color: {c['text_muted']};
        background: transparent;
    }}

    QPushButton {{
        background-color: {c['bg_card_alt']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 7px;
        padding: 7px 14px;
        font-weight: 600;
    }}

    QPushButton:hover {{
        background-color: #233552;
        border-color: #364C6E;
    }}

    QPushButton:pressed {{
        background-color: #192840;
    }}

    QPushButton:disabled {{
        color: {c['text_dim']};
        background-color: #121B2B;
        border-color: #1E293B;
    }}

    QPushButton#PrimaryButton {{
        background-color: {c['primary']};
        color: #052E20;
        border: 1px solid {c['primary']};
        font-weight: 700;
    }}

    QPushButton#PrimaryButton:hover {{
        background-color: {c['primary_hover']};
        border-color: {c['primary_hover']};
        color: #FFFFFF;
    }}

    QPushButton#PrimaryButton:pressed {{
        background-color: {c['primary_pressed']};
        color: #FFFFFF;
    }}

    QPushButton#PrimaryButton:disabled {{
        background-color: #163C32;
        border-color: #163C32;
        color: #5C8378;
    }}

    QPushButton#DangerButton {{
        background-color: #3B1822;
        color: #FCA5A5;
        border: 1px solid #7F1D1D;
    }}

    QPushButton#DangerButton:hover {{
        background-color: {c['danger_hover']};
        color: #FFFFFF;
    }}

    QPushButton#ToggleButton:checked {{
        background-color: #123B32;
        color: #6EE7B7;
        border: 1px solid {c['primary']};
    }}

    QPushButton#IconButton {{
        padding: 4px 6px;
        min-height: 22px;
    }}

    QPushButton#FilterPill {{
        background-color: {c['bg_input']};
        color: {c['text_muted']};
        border: 1px solid {c['border']};
        border-radius: 12px;
        padding: 3px 10px;
        font-size: 11px;
        font-weight: 600;
    }}

    QPushButton#FilterPill:hover {{
        color: {c['text']};
        border-color: #3B5278;
    }}

    QPushButton#FilterPill:checked {{
        background-color: #123B32;
        color: #6EE7B7;
        border: 1px solid {c['primary']};
    }}

    QPushButton#MicroButton {{
        background-color: {c['bg_input']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 11px;
        font-weight: 600;
    }}

    QPushButton#MicroButton:hover {{
        background-color: #233552;
        border-color: {c['primary']};
    }}

    QPushButton#NavButton {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        text-align: left;
        padding: 10px 14px;
        font-size: 13px;
        font-weight: 600;
        color: {c['text_muted']};
    }}

    QPushButton#NavButton:hover {{
        background-color: #162236;
        color: {c['text']};
    }}

    QPushButton#NavButton:checked {{
        background-color: #11302B;
        color: #6EE7B7;
        border: 1px solid #1E5A49;
    }}

    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {c['bg_input']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        padding: 6px 10px;
    }}

    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border-color: {c['border_focus']};
    }}

    QComboBox QAbstractItemView {{
        background-color: {c['bg_card']};
        color: {c['text']};
        selection-background-color: #1E3A5F;
        border: 1px solid {c['border']};
    }}

    QTableWidget {{
        background-color: {c['bg_input']};
        alternate-background-color: #121D2E;
        color: {c['text']};
        gridline-color: #1E2C42;
        border: 1px solid {c['border']};
        border-radius: 8px;
        selection-background-color: #1C3554;
        selection-color: #FFFFFF;
    }}

    QHeaderView::section {{
        background-color: {c['bg_card_alt']};
        color: {c['text_muted']};
        font-weight: 700;
        font-size: 11px;
        padding: 7px 8px;
        border: none;
        border-bottom: 1px solid {c['border']};
    }}

    QTabWidget::pane {{
        border: 1px solid {c['border']};
        border-radius: 8px;
        background-color: {c['bg_card']};
    }}

    QTabBar::tab {{
        background-color: {c['bg_input']};
        color: {c['text_muted']};
        padding: 7px 14px;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
        margin-right: 4px;
        font-weight: 600;
    }}

    QTabBar::tab:selected {{
        background-color: {c['bg_card_alt']};
        color: #6EE7B7;
        border-bottom: 2px solid {c['primary']};
    }}

    QProgressBar {{
        background-color: {c['bg_input']};
        border: 1px solid {c['border']};
        border-radius: 5px;
        text-align: center;
        height: 10px;
        color: transparent;
    }}

    QProgressBar::chunk {{
        background-color: {c['primary']};
        border-radius: 4px;
    }}

    QSlider::groove:horizontal {{
        background-color: #1E2D45;
        height: 6px;
        border-radius: 3px;
    }}

    QSlider::sub-page:horizontal {{
        background-color: {c['primary']};
        border-radius: 3px;
    }}

    QSlider::handle:horizontal {{
        background-color: #E2E8F0;
        border: 2px solid {c['primary']};
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 7px;
    }}

    QScrollBar:vertical {{
        background-color: {c['bg_input']};
        width: 10px;
        border-radius: 5px;
    }}

    QScrollBar::handle:vertical {{
        background-color: #2B3D5B;
        border-radius: 5px;
        min-height: 24px;
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """
