"""The retro desktop look, shared with Tool Box: colors, style sheet, icons and drawn panels."""
import time
from pathlib import Path

from PySide6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QStyle,
                               QStyledItemDelegate, QVBoxLayout, QWidget)

SHADOW, TITLE_H = 5, 30
ASSETS = Path(__file__).parent / "assets"
INK = "#1C1B19"  # for drawing on the colored chips, which look the same in both themes

LIGHT = dict(desk="#F3E9D5", wave="#A8D8D9", paper="#FDF4E5", card="#F2E8D4", ink=INK, muted="#6B6455", off="#B5AB98",
             pick="#A8D8D9", on_pick=INK, accent="#1976B5", hover="#1F86CB", on_accent="#FFFFFF", shade=INK,
             coral="#E9806E", checker="#E9DFCB")
DARK = dict(desk="#20262B", wave="#1C4A50", paper="#2A2F33", card="#353B40", ink="#F4EBDA", muted="#B5AC9B", off="#6E6A62",
            pick="#2E7479", on_pick="#FFFFFF", accent="#5DB3E6", hover="#7CC4EE", on_accent="#10202B", shade="#0B0D0F",
            coral="#E9806E", checker="#3A4045")
C = dict(LIGHT)  # the active theme; everything reads it while painting

QSS = """
* {{ font-family: "Space Mono", "Consolas", "Courier New", monospace; font-size: 13px; color: {ink}; }}
QMainWindow, QDialog {{ background: {paper}; }}
QToolTip {{ background: {paper}; color: {ink}; border: 2px solid {ink}; padding: 5px; }}
QLabel {{ background: transparent; }}
#muted, #section {{ color: {muted}; }}
#section {{ font-size: 11px; font-weight: 700; letter-spacing: 2px; padding-top: 6px; }}
#brand, #path, #clock, #value {{ font-weight: 700; }}
#brand {{ font-size: 15px; }}
#toolTitle {{ font-size: 21px; font-weight: 700; }}
#chip {{ color: #1C1B19; border: 2px solid {ink}; border-radius: 7px; padding: 2px 8px; font-size: 11px; font-weight: 700; }}
#plainChip, #pill {{ background: {paper}; border: 2px solid {ink}; border-radius: 8px; padding: 3px 9px; font-size: 12px; }}
#plainChip {{ padding: 2px 8px; font-size: 11px; font-weight: 700; }}
#card, #note {{ background: {card}; border: 2px solid {ink}; border-radius: 10px; }}
#note {{ border-style: dashed; }}
#formula {{ background: {accent}; color: {on_accent}; border: 2px solid {ink}; border-radius: 10px; padding: 10px 14px;
            font-family: "Cambria Math", "Cambria", serif; font-size: 18px; }}
#stepNumber {{ background: {ink}; color: {paper}; border-radius: 9px; font-size: 11px; font-weight: 700; }}

QPushButton, QToolButton {{ background: {paper}; border: 2px solid {ink}; border-bottom-width: 4px; border-radius: 8px;
    padding: 5px 9px; font-weight: 700; }}
QPushButton:hover, QToolButton:hover, QPushButton:checked {{ background: {pick}; color: {on_pick}; }}
QPushButton:focus {{ background: {card}; }}
QPushButton:pressed {{ border-bottom-width: 2px; margin-top: 2px; }}
QPushButton:disabled {{ color: {off}; border-color: {off}; background: {paper}; }}
#primary {{ background: {accent}; color: {on_accent}; }}
#primary:hover, #primary:focus {{ background: {hover}; color: {on_accent}; }}
#primary:disabled {{ background: {card}; color: {off}; }}
#menu {{ border: none; background: transparent; padding: 4px 9px; border-radius: 6px; font-weight: 400; }}
#menu:hover, #menu:focus {{ background: {pick}; color: {on_pick}; }}
#menu::menu-indicator {{ image: none; width: 0; }}
#segments {{ background: {paper}; border: 2px solid {ink}; border-bottom-width: 4px; border-radius: 9px; }}
#segment {{ border: none; border-radius: 6px; padding: 4px 10px; background: transparent; color: {muted}; }}
#segment:hover, #segment:focus {{ background: {pick}; color: {on_pick}; }}
#segment:checked {{ background: {ink}; color: {paper}; }}
#segment:pressed {{ margin: 0; }}

QMenu {{ background: {paper}; border: 2px solid {ink}; padding: 4px; }}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background: {pick}; color: {on_pick}; }}
QMenu::item:disabled {{ color: {off}; }}
QMenu::separator {{ height: 2px; background: {ink}; margin: 4px 6px; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {paper}; border: 2px solid {ink}; border-radius: 7px;
    padding: 4px 8px; min-height: 20px; selection-background-color: {accent}; selection-color: {on_accent}; }}
#search {{ border-bottom-width: 4px; border-radius: 9px; padding: 6px 10px; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {accent}; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: url("{assets}/down-{name}.svg"); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {paper}; border: 2px solid {ink}; outline: 0;
    selection-background-color: {pick}; selection-color: {on_pick}; }}
QCheckBox {{ spacing: 9px; font-weight: 700; }}
QCheckBox::indicator, QTableWidget::indicator {{ width: 16px; height: 16px; background: {paper}; border: 2px solid {ink};
    border-radius: 5px; }}
QCheckBox::indicator:checked, QTableWidget::indicator:checked {{ background: {accent};
    image: url("{assets}/check-{name}.svg"); }}
QCheckBox::indicator:focus {{ border-color: {accent}; }}

QSlider {{ min-height: 24px; }}
QSlider::groove:horizontal {{ height: 8px; background: {paper}; border: 2px solid {ink}; border-radius: 6px; }}
QSlider::sub-page:horizontal {{ background: {pick}; border: 2px solid {ink}; border-radius: 6px; }}
QSlider::handle:horizontal {{ background: {ink}; width: 14px; margin: -4px 0; border-radius: 5px; }}
QSlider::handle:horizontal:focus {{ background: {accent}; }}
QSlider::groove:horizontal:disabled, QSlider::sub-page:horizontal:disabled {{ background: {card}; border-color: {off}; }}
QSlider::handle:horizontal:disabled {{ background: {off}; }}

QListWidget {{ background: transparent; border: none; outline: 0; }}
QListWidget::item {{ padding: 4px 6px; margin: 1px 2px; border-radius: 7px; border: 2px solid transparent; }}
QListWidget::item:hover:enabled {{ background: {card}; }}
QListWidget::item:selected {{ background: {pick}; color: {on_pick}; border-color: {ink}; }}
QListWidget::item:disabled {{ color: {muted}; font-size: 11px; }}
QTableWidget {{ background: {paper}; border: 2px solid {ink}; border-radius: 7px; gridline-color: {card}; outline: 0;
    selection-background-color: {pick}; selection-color: {on_pick}; }}
QHeaderView, QHeaderView::section {{ background: {card}; color: {muted}; border: none; padding: 4px; font-weight: 700; }}

QGraphicsView {{ background: transparent; border: none; }}
QScrollArea, #page {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {ink}; border-radius: 3px; margin-left: 2px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


def use(dark):
    """Switch the whole app to a theme."""
    C.update(DARK if dark else LIGHT)
    app = QApplication.instance()
    if app.style().name() != "fusion":
        app.setStyle("Fusion")  # the Windows style ignores parts of the style sheet
    role, p = QPalette.ColorRole, QPalette()
    for key, roles in (("paper", (role.Window, role.Base, role.Button, role.AlternateBase)), ("pick", (role.Highlight,)),
                       ("ink", (role.WindowText, role.Text, role.ButtonText)), ("on_pick", (role.HighlightedText,)),
                       ("muted", (role.PlaceholderText,))):
        for r in roles:
            p.setColor(r, QColor(C[key]))
    app.setPalette(p)
    app.setStyleSheet(QSS.format(**C, assets=ASSETS.as_posix(), name="dark" if dark else "light"))


# ---------------------------------------------------------------------- icons

SHAPES = {  # on a 24 x 24 grid. f = the group's color, i = ink, p = paper
    "open": '<path fill="{f}" d="M2.5 19V5h6l2 2.5h9V11M2.5 19l3-8h17l-3 8z"/>',
    "crop": '<path fill="{f}" d="M7 7h10v10H7z"/><path fill="none" d="M7 2.5V17h14.5M2.5 7H17v14.5"/>',
    "background": '<path fill="{p}" stroke-dasharray="2.5 2.5" d="M3 3h18v18H3z"/>'
                  '<path fill="{f}" d="M6.5 21c0-9 11-9 11 0z"/><circle fill="{f}" cx="12" cy="9.5" r="3.5"/>',
    "kind": '<path fill="{p}" d="M7 3h14v14H7z"/><path fill="{f}" d="M3 7h14v14H3z"/>'
            '<path fill="none" d="M5 18l3.5-5 3 3 1.5-2 2 4"/>',
    "colors": '<circle fill="{f}" cx="12" cy="7.5" r="5"/><circle fill="{p}" cx="7.5" cy="15.5" r="5"/>'
              '<circle fill="{i}" cx="16.5" cy="15.5" r="5"/>',
    "denoise": '<path fill="{p}" d="M3 3h18v18H3z"/><path fill="{f}" d="M12 3h9v18h-9z"/>'
               '<path fill="none" d="M6 7v.1M9 9.5v.1M6 12v.1M9 15v.1M6 17.5v.1"/>',
    "smooth": '<path fill="none" stroke="{f}" stroke-width="5" d="M3 17C8 3 15 21 21 7"/>'
              '<path fill="none" d="M3 17l4-7 4 3 4 2 6-8"/>',
    "speck": '<circle fill="{f}" cx="10" cy="13" r="7"/><path fill="none" d="M18 3l3 3M21 3l-3 3M20 18v.1"/>',
    "corners": '<path fill="{f}" d="M4 21V12a8 8 0 0 1 8-8h9v17z"/><path fill="none" d="M4 8V4h4"/>',
    "shapes": '<path fill="{p}" d="M10 10h11v11H10z"/><circle fill="{f}" cx="9" cy="9" r="6"/>',
    "subpixel": '<path fill="{p}" d="M3 3h18v18H3z"/><path fill="{f}" d="M3 21V12L21 5v16z"/>'
                '<path fill="none" stroke-width="1" d="M9 3v18M15 3v18M3 9h18M3 15h18"/>',
    "symmetry": '<path fill="{f}" d="M9.5 5v14L2.5 19z"/><path fill="{p}" d="M14.5 5v14l7 0z"/>'
                '<path fill="none" stroke-dasharray="2 2.5" d="M12 2.5v19"/>',
    "centerline": '<path fill="none" stroke="{f}" stroke-width="8" d="M5 19C5 8 19 16 19 5"/>'
                  '<path fill="none" d="M5 19C5 8 19 16 19 5"/>',
    "palette": '<path fill="{f}" d="M12 3a9 9 0 1 0 0 18c2 0 2-1.500 1.500-3s.5-2.500 2-2.500H18c2 0 3-1.500 3-3.500 0-5-4-9-9-9z"/>'
               '<path fill="none" stroke-width="2.600" d="M7.500 12v.1M9.500 7.500v.1M14.500 7.500v.1"/>',
    "pieces": '<path fill="{f}" d="M3 3h12v12H3z"/><path fill="{p}" d="M10 9l11 5-5 1.700L13.500 21z"/>',
    "mode": '<path fill="{f}" d="M3 8h18v9H3z"/><path fill="{p}" d="M7 3h10v5H7zM7 14h10v7H7z"/>',
    "size": '<path fill="{f}" d="M2.500 8h19v9h-19z"/><path fill="none" d="M6.500 8v4M10.500 8v3M14.500 8v4M18.500 8v3"/>',
    "export": '<path fill="{f}" d="M3 3h15l3 3v15H3z"/><path fill="{p}" d="M8 3h7v5H8zM7 13h10v8H7z"/>',
    "outline": '<path fill="none" stroke="{f}" stroke-width="5" d="M12 4l9 16H3z"/><path fill="none" d="M12 4l9 16H3z"/>',
    "layout": '<path fill="{p}" d="M9 9h12v12H9z"/><path fill="{f}" d="M3 3h12v12H3z"/>',
    "groups": '<path fill="{p}" stroke-dasharray="2.500 2.500" d="M2.500 2.500h19v19h-19z"/>'
              '<circle fill="{f}" cx="9" cy="9" r="3.500"/><path fill="{f}" d="M12 13h6v5h-6z"/>',
    "machine": '<path fill="{f}" d="M8 3h8v7l-4 5-4-5z"/><path fill="none" d="M12 15v3M3 21h4M10 21h4M17 21h4"/>',
    "curves": '<path fill="none" d="M4 19C4 8 12 5 20 5"/><path fill="{f}" d="M2 17h4v4H2zM18 3h4v4h-4z"/>',
    "samples": '<path fill="{p}" d="M2.500 4h19v16h-19z"/><path fill="{f}" d="M4.500 17.500l5-7 3.500 4 2.500-2.500 4 5.500z"/>'
               '<circle fill="{c}" cx="16" cy="8" r="1.700"/>',
    "reset": '<path fill="{p}" d="M5 6.500h14V21H5z"/><path fill="none" d="M3 6.500h18M9.500 6V3h5v3M9 10v7.500M12 10v7.500M15 10v7.500"/>',
    "logo": '<path fill="{f}" d="M3 3h18v18H3z"/><path fill="none" stroke="{p}" d="M6 17C7 8 12 7 18 7"/>'
            '<path fill="{p}" d="M4.500 15.500h3v3h-3zM16.500 5.500h3v3h-3z"/>',
}


def picture(name, size, fill):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" stroke="{C["ink"]}" stroke-width="1.6" '
           'stroke-linecap="round" stroke-linejoin="round">'
           + SHAPES[name].format(f=fill, i=C["ink"], p=C["paper"], c=C["coral"]) + "</svg>")
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    QSvgRenderer(QByteArray(svg.encode())).render(p)
    p.end()
    pix.setDevicePixelRatio(2)
    return pix


def plain_icon(pix):
    """An icon that Qt neither tints when selected nor fades when disabled."""
    icon = QIcon()
    for mode in (QIcon.Mode.Normal, QIcon.Mode.Disabled, QIcon.Mode.Selected):
        icon.addPixmap(pix, mode)
    return icon


def swatch(color, w=32, h=16):
    pix = QPixmap(w * 2, h * 2)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor(C["ink"]), 3))
    p.setBrush(QColor(color))
    p.drawRoundedRect(QRectF(2, 2, w * 2 - 4, h * 2 - 4), 6, 6)
    p.end()
    pix.setDevicePixelRatio(2)
    return plain_icon(pix)


# --------------------------------------------------------------------- panels

def _panel(p, w, h, radius=11):
    """Outline with a hard shadow. Returns the rectangle of the panel itself."""
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    r = QRectF(1.5, 1.5, w - SHADOW - 3, h - SHADOW - 3)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(C["shade"]))
    p.drawRoundedRect(r.translated(SHADOW, SHADOW), radius, radius)
    p.setPen(QPen(QColor(C["ink"]), 2))
    p.setBrush(QColor(C["paper"]))
    p.drawRoundedRect(r, radius, radius)
    return r


class Desktop(QWidget):
    """The background: paper with big soft waves."""

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(C["desk"]))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(C["wave"]))
        wave = QPainterPath(QPointF(0, h * 0.2))
        wave.cubicTo(w * 0.3, h * 0.15, w * 0.45, h * 0.5, w * 0.7, h * 0.38)
        wave.cubicTo(w * 0.85, h * 0.3, w * 0.9, h * 0.2, w, h * 0.15)
        wave.lineTo(w, h * 0.5)
        wave.cubicTo(w * 0.8, h * 0.55, w * 0.6, h * 0.85, w * 0.35, h * 0.78)
        wave.cubicTo(w * 0.2, h * 0.75, w * 0.1, h * 0.6, 0, h * 0.63)
        p.drawPath(wave)
        low = QPainterPath(QPointF(w * 0.55, h))
        low.cubicTo(w * 0.7, h * 0.85, w * 0.85, h * 0.98, w, h * 0.75)
        low.lineTo(w, h)
        p.drawPath(low)


class RetroWindow(QWidget):
    """A panel that looks like an old desktop window."""

    def __init__(self, title):
        super().__init__()
        self.title = title
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(12, TITLE_H + 10, 12 + SHADOW, 12 + SHADOW)
        self.body.setSpacing(8)

    def set_title(self, title):
        self.title = title
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        r = _panel(p, self.width(), self.height())
        y = r.top() + TITLE_H
        p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        for x in (16, 33):
            p.drawEllipse(QPointF(r.left() + x, r.top() + TITLE_H / 2), 5.5, 5.5)
        font = QFont(self.font())
        font.setBold(True)
        p.setFont(font)
        room = QRectF(r.left() + 46, r.top(), r.width() - 92, TITLE_H)
        text = p.fontMetrics().elidedText(self.title, Qt.TextElideMode.ElideMiddle, int(room.width()))
        p.drawText(room, Qt.AlignmentFlag.AlignCenter, text)


class TopBar(QWidget):
    """App name and menus on the left, file path in the middle, date and time on the right."""

    def __init__(self, name, menus, theme_clicked):
        super().__init__()
        self.setFixedHeight(42 + SHADOW)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 3, 16 + SHADOW, 3 + SHADOW)
        row.setSpacing(3)
        self.logo = QLabel()
        row.addWidget(self.logo)
        row.addSpacing(4)
        row.addWidget(QLabel(name, objectName="brand"))
        row.addSpacing(8)
        for text, menu in menus:
            button = QPushButton(text, objectName="menu")
            button.setMenu(menu)
            row.addWidget(button)
        self.path = Elided(objectName="path", alignment=Qt.AlignmentFlag.AlignCenter)
        row.addWidget(self.path, 1)
        self.theme_btn = QPushButton(objectName="menu")
        self.theme_btn.setToolTip("Switch between light and dark (Ctrl+D)")
        self.theme_btn.clicked.connect(theme_clicked)
        row.addWidget(self.theme_btn)
        row.addSpacing(8)
        self.clock = QLabel(objectName="clock")
        row.addWidget(self.clock)
        timer = QTimer(self, interval=1000)
        timer.timeout.connect(self.tick)
        timer.start()
        self.tick()

    def tick(self):
        now = time.localtime()
        self.clock.setText(time.strftime("%a %b ", now) + f"{now.tm_mday}  {now.tm_hour % 12 or 12}:{now.tm_min:02} "
                           + ("PM" if now.tm_hour >= 12 else "AM"))

    def paintEvent(self, _):
        _panel(QPainter(self), self.width(), self.height())


class DeskIcon(QPushButton):
    """A big icon on the desktop with its name below. Works with the keyboard too."""

    def __init__(self, name, text, clicked):
        super().__init__(text)
        self.name = name
        self.setFixedSize(82, 84)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.clicked.connect(clicked)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.underMouse() or self.hasFocus():
            glow = QColor(C["paper"])
            glow.setAlpha(170)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(glow)
            p.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 10, 10)
        p.setOpacity(1 if self.isEnabled() else 0.4)
        fill = {"export": C["accent"], "reset": C["paper"]}.get(self.name, C["wave"])
        p.drawPixmap(18, 8, picture(self.name, 46, fill))
        p.setPen(QColor(C["ink"]))
        p.drawText(QRectF(0, 57, self.width(), 22), Qt.AlignmentFlag.AlignCenter, self.text())


class Elided(QLabel):
    """Ends in … when there is too little room; the tooltip then has the whole text."""

    def __init__(self, text="", **options):
        super().__init__(**options)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(40)
        self.full = ""
        self.setText(text)

    def setText(self, text):
        self.full = text
        self.setToolTip(text)
        self.fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()

    def fit(self):
        room = self.contentsRect().width() - 6
        super().setText(self.fontMetrics().elidedText(self.full, Qt.TextElideMode.ElideRight, room))


class WithValue(QStyledItemDelegate):
    """List rows with the current setting on the right."""
    ROLE = Qt.ItemDataRole.UserRole + 1

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        value = index.data(self.ROLE)
        if value:
            chosen = option.state & QStyle.StateFlag.State_Selected
            painter.save()
            painter.setPen(QColor(C["on_pick" if chosen else "muted"]))
            painter.drawText(option.rect.adjusted(0, 0, -12, 0),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, value)
            painter.restore()

    def sizeHint(self, option, index):
        return QSize(super().sizeHint(option, index).width(), 31)


def load_fonts():
    """Any font files put into the fonts folder, such as Space Mono."""
    for f in (Path(__file__).parent / "fonts").glob("*.ttf"):
        QFontDatabase.addApplicationFont(str(f))
