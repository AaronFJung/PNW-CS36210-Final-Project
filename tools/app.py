"""Pick a drive and a version, then watch the saved YOLO results and label the real signs. Run 2_yolo.ipynb first.
Run: python tools/app.py, or python tools/app.py day v1 to skip the start screen."""
import csv
import math
import shutil
import subprocess
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import suppress
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import yaml
from PyQt6.QtCore import QElapsedTimer, QEvent, QEventLoop, QPoint, QPointF, QRectF, QSize, Qt, QTimer, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QIntValidator,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRegion,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

TITLE = "CS 36210 AJ Final Project"
ROOT = Path(__file__).resolve().parent.parent  # the project folder
DRIVES, VERSIONS = ROOT / "data" / "drive", ROOT / "versions"
SIGNS = DRIVES / "signs.yaml"  # the real signs, shared by every drive
GRAY, DARK = QColor("#9ca3af"), QColor("#374151")
PILL = QColor("#f3f4f6")  # the cards, and behind the play button and the time
CROP = 26, 32  # the size of the pictures the classifiers get, the same as in 3_classifiers.ipynb
FADE_TIME = 100  # milliseconds a card or a color takes to change
BLUE = QColor("#2563eb")  # seeing something outside a real sign's span
FLICKER = 5  # a sign only counts if it's seen in this many frames (1/4 second)
LOST_FOR = 0.5  # "not detected" only shows if it lasts this many seconds, so it doesn't flash
SEEN_FOR = 0.25  # seconds a sign still counts as being seen after it was last found
BOX_SCALE = 0.007  # box line thickness compared to the video's size on screen (YOLO uses 0.003)
SKIP = 3  # seconds to skip with Shift and an arrow key
MOST_ZOOM = 10  # seconds on the timeline when zoomed in all the way
LEAD = 4  # skipping to an event or sign starts this many seconds before it
EDGE = 27  # pixels around the video, the cards and the timeline
# How ffmpeg saves a clip
CLIPS = {"MP4": ["-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
         "GIF": ["-vf", "fps=10,scale='min(800,iw)':-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"]}
GOOD = 0.5  # a sign seen for less of its time than this is orange
HONDA, SIGN, OTHER = "honda_speed_limit", "sign", "other"  # other is anything YOLO saw outside a real sign's span
# Best on the drives first. Each card has a column in the speeds file.
CLASSIFIERS = {"Neural Network": "neural_network", "Logistic Regression": "logistic_regression",
               "Decision Tree": "decision_tree", "k-Nearest Neighbors": "knn"}
# The speeds on the cards. On the timeline, each classifier has a quarter of a sign's bar, and it has its color if it read
# that sign right. A long bar goes left to right. A short one goes top left, top right, bottom left, then bottom right.
SOURCE_COLORS = {"honda": QColor("#111827"), "neural_network": QColor("#1e3a8a"), "logistic_regression": QColor("#3b82f6"),
                 "decision_tree": QColor("#0e7490"), "knn": QColor("#64748b")}  # blues and grays, because green is the default
DETECTED = "detected_speed_limit"  # a speed that Honda Sensing or a classifier read
VOTE = 1  # seconds of guesses that vote on the speed a classifier's card shows
CLEAR = 2  # the speeds go away this many seconds before the next sign
HONDA_WAIT = 3  # Honda usually reads a sign just after it's gone, so a reading this many seconds later still counts for it
FROM, UNTIL, HIDE, DELETE = ("Visible from here", "Visible until here", "Not visible on this drive",
                             "Delete on every drive")  # the sign menu
# Add new annotation types here
MARK_COLORS = {"bookmark": QColor("#7c3aed"), SIGN: QColor("#16a34a"), OTHER: QColor("#93c5fd")}
WRONG = QColor("#d1d5db")  # the part of a sign's bar for a classifier that read it wrong
PARTLY, MISSED = QColor("#f59e0b"), QColor("#dc2626")  # orange and red only mean something went wrong
MARK_NAMES = {"bookmark": "Driver Bookmark", SIGN: "Real Sign", OTHER: "Seen Outside a Real Sign"}  # shown when hovering

STYLE = """
QWidget { background: white; color: #111827; font-family: Figtree, "Segoe UI"; font-size: 14px; font-weight: 500; }
QComboBox { border: 1px solid #d1d5db; border-radius: 6px; padding: 6px; }
QComboBox::drop-down { border: none; width: 24px; }
QMenu { border: 1px solid #d1d5db; }
QMenu::item { padding: 6px 24px; }
QMenu::item:selected { background: #f3f4f6; }
QPushButton { border: 1px solid #d1d5db; border-radius: 6px; padding: 6px 16px; font-weight: 600; }
QPushButton:disabled { color: #9ca3af; }
QScrollBar:vertical { width: 12px; }
QScrollBar::handle:vertical { background: #d1d5db; border-radius: 3px; margin: 3px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
"""


def drive_names():
    return sorted(folder.parent.name for folder in DRIVES.glob("*/road.mp4"))


def version_names():
    names = {file.parent.parent.name for file in VERSIONS.glob("*/drives/*.csv")}  # only versions with saved results
    return sorted(names, key=lambda name: (len(name), name))  # so v10 comes after v9


def results_file(drive, version):
    return VERSIONS / version / "drives" / f"{drive}.csv"


def load_boxes(file):
    """Returns {frame: [(confidence, x, y, w, h), ...]} with the surest sign first."""
    signs = {}
    with open(file, newline="", encoding="utf-8") as rows:
        for row in csv.DictReader(rows):
            box = tuple(float(row[name]) for name in ("confidence", "x", "y", "width", "height"))
            signs.setdefault(int(row["frame"]), []).append(box)
    return {frame: sorted(boxes, reverse=True) for frame, boxes in signs.items()}


def load_signs(file):
    """The boxes without the flickers."""
    return without_flickers(load_boxes(file))


def without_flickers(signs):
    """Only keeps signs that were seen in enough frames. A sign that's lost and found again in 1/4 second is the same one."""
    tracks, live = [], []
    for frame, boxes in sorted(signs.items()):
        live = [track for track in live if frame - track[-1][0] <= FLICKER]
        free = live[:]
        for box in boxes:
            # The same sign is the one that was seen most recently, then the closest one
            found = min(((frame - last, math.dist(box[1:3], old[1:3]), place) for place, track in enumerate(free)
                         for last, old in track[-1:] if near(old, box, frame - last)), default=None)
            if found:
                free.pop(found[2]).append((frame, box))
            else:
                live.append([(frame, box)])
                tracks.append(live[-1])
    steady = {}
    for frame, box in sorted((spot for track in tracks if len(track) >= FLICKER for spot in track), reverse=True):
        steady.setdefault(frame, []).append(box)  # the surest sign is still first
    return dict(sorted(steady.items()))


def whole_signs(signs):
    """Leaves out signs cut off by the edge of the video."""
    return {frame: whole for frame, boxes in signs.items() if (whole := [box for box in boxes if is_whole(box)])}


def load_guesses(file, frames_to_keep):
    """Returns {column: ([frame, ...], [guess, ...])} for each classifier. Empty if they haven't run on this drive."""
    guesses = {column: ([], []) for column in CLASSIFIERS.values()}
    if file.exists():
        with open(file, newline="", encoding="utf-8") as rows:
            for row in csv.DictReader(rows):
                if int(row["frame"]) not in frames_to_keep:
                    continue
                for column, (frames, answers) in guesses.items():
                    frames.append(int(row["frame"]))
                    answers.append(row[column])
    return guesses


def vote(answers):
    """The most common answer. None if there are no answers or it's a tie."""
    top = Counter(answers).most_common(2)
    return None if not top or len(top) == 2 and top[0][1] == top[1][1] else top[0][0]


def detect(source, frames, answers, fps):
    """Every time a classifier's speed changes. The last second of guesses votes on it, and a tie or
    "not a speed limit" keeps the old speed."""
    found, first = [], 0
    for place, frame in enumerate(frames):
        while frames[first] <= frame - VOTE * fps:
            first += 1
        winner = vote(answers[first:place + 1])
        if winner and winner.isdigit() and (not found or found[-1]["speed"] != int(winner)):
            found.append({"type": DETECTED, "source": source, "frame": frame, "speed": int(winner)})
    return found


def is_whole(box, edge=0.005):
    """False if the box touches the edge of the video."""
    _, x, y, w, h = box
    return min(x - w / 2, y - h / 2) > edge and max(x + w / 2, y + h / 2) < 1 - edge


def near(a, b, frames):
    """True if box b could be the same sign as box a, moved over some frames."""
    reach = 1.5 * max(a[3], a[4], b[3], b[4]) * frames
    return abs(a[1] - b[1]) <= reach and abs(a[2] - b[2]) <= reach


def load_marks(video, frame_count):
    file = video.with_name(f"{video.stem}_annotations.yaml")
    if not file.exists():
        return []
    marks = (yaml.safe_load(file.read_text(encoding="utf-8")) or {}).get("annotations") or []
    return [m for m in marks if 0 <= m["frame"] < frame_count]


def load_dash(video):
    """Everything Honda's dash showed, from 4_results.ipynb: the frames where it changed, and the speed (0 is blank).
    None if the drive doesn't have the file yet."""
    file = video.with_name(f"{video.stem}_honda.csv")
    if not file.exists():
        return None
    rows = np.loadtxt(file, delimiter=",", skiprows=1, dtype=int, ndmin=2)
    return [int(f) for f in rows[:, 0]], [int(v) for v in rows[:, 1]]


def load_gps(video):
    """One row per GPS point: frame, latitude, longitude, heading. None if the drive has no GPS file."""
    file = video.with_name(f"{video.stem}_gps.csv")
    return np.loadtxt(file, delimiter=",", skiprows=1, ndmin=2) if file.exists() else None


def load_labels():
    """The real signs, and the ID the next new one gets. IDs are never used twice."""
    return yaml.safe_load(SIGNS.read_text(encoding="utf-8")) if SIGNS.exists() else {"next_id": 1, "signs": []}


def save_yaml(file, data):
    new = file.with_suffix(".new")  # so a crash can't leave a half-written file
    new.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    new.replace(file)


def passes(gps, sign):
    """The frames where the car passes a sign: within 20 meters and facing about the same way."""
    north = (gps[:, 1] - sign["latitude"]) * 111320
    east = (gps[:, 2] - sign["longitude"]) * 111320 * math.cos(math.radians(sign["latitude"]))
    away = np.hypot(north, east)
    turn = np.abs((gps[:, 3] - sign["heading"] + 180) % 360 - 180)
    near = np.flatnonzero((away <= 20) & (turn <= 45))
    if not len(near):
        return []
    groups = np.split(near, np.flatnonzero(np.diff(near) > 50) + 1)  # 50 points (10 seconds) apart is a new pass
    return [int(gps[group[np.argmin(away[group])], 0]) for group in groups]


def sign_spans(sign, drive, gps, fps):
    """The frames a real sign can be seen on a drive: [[start, end], ...]."""
    spans = [list(span) for span in sign["spans"].get(drive, [])]  # the ones labeled on this drive
    if gps is None:
        return spans
    starts = passes(gps, sign["start"])
    for end in passes(gps, sign["end"]):  # the rest come from GPS
        near = [start for start in starts if end - 60 * fps <= start < end]
        start = max(near) if near else max(round(end - LEAD * fps), 0)
        if not any(a <= end + 10 * fps and start <= b + 10 * fps for a, b in spans):  # close by is the same sign
            spans.append([start, end])
    return spans


def to_image(picture):
    """Turns an OpenCV picture into one the window can draw."""
    height, width = picture.shape[:2]
    return QImage(picture.tobytes(), width, height, width * 3, QImage.Format.Format_BGR888).copy()


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


class Loading(QWidget):
    """A white cover over the whole window, with one line of slowly fading text."""

    def __init__(self, parent):
        super().__init__()
        QWidget.setParent(self, parent)
        self.text, self.cover, self.clock = "", 0.0, QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.step)
        self.hide()

    def start(self, text):
        self.text = text
        self.cover = 0.0 if self.window().isVisible() else 1.0  # no fade in if the window isn't open yet
        self.clock.start()
        self.timer.start(16)
        self.raise_()
        self.show()
        self.setFocus()

    def stop(self):
        """Removes the text right away and fades the cover out."""
        self.text = ""
        self.clock.start()
        self.raise_()

    def step(self):
        if self.text:
            self.cover = min(self.cover + 16 / 200, 1.0)  # fades in over 0.2 seconds
        else:
            self.cover = 1 - self.clock.elapsed() / 500  # fades out over 0.5 seconds
            if self.cover <= 0:
                self.timer.stop()
                self.hide()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setOpacity(max(self.cover, 0.0))
        painter.fillRect(self.rect(), Qt.GlobalColor.white)
        seconds = self.clock.elapsed() / 1000 - 0.7  # plain white for 0.7 seconds, so quick loads never flash the text
        if self.text and seconds >= 0:
            painter.setOpacity(0.25 + 0.75 * (1 - math.cos(math.pi * seconds)) / 2)  # 25% to 100% and back every 2 seconds
            font = self.font()
            font.setPixelSize(round(min(max(self.width() * 0.024, 20), 44)))
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.setPen(QColor("#1b1b1f"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text)


class Modal(QWidget):
    """Dims the window and asks something in a white card."""

    def __init__(self, parent):
        super().__init__()
        QWidget.setParent(self, parent)
        self.loop, self.choice, self.names = QEventLoop(self), None, []
        self.card, self.text, self.row = QFrame(), QLabel(), QHBoxLayout()
        self.check = Switch()  # an extra on/off choice, only for some questions
        self.card.setStyleSheet("QFrame { background: white; border-radius: 28px; } QLabel { font-size: 16px; font-weight: 600; }"
                                "QPushButton { border: none; border-radius: 20px; padding: 0 20px; font-weight: 600; }")
        self.text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.row.setSpacing(12)
        inside = QVBoxLayout(self.card)
        inside.setContentsMargins(28, 28, 28, 28)
        inside.setSpacing(20)
        inside.addWidget(self.text)
        inside.addWidget(self.check, alignment=Qt.AlignmentFlag.AlignCenter)
        inside.addLayout(self.row)
        outer = QVBoxLayout(self)
        outer.addWidget(self.card, alignment=Qt.AlignmentFlag.AlignCenter)
        self.hide()

    def ask(self, text, names, toggle=None, checked=False):
        """Returns the name of the button that was clicked, or None. With toggle, it also shows a switch with that text.
        Read self.check.isChecked() afterwards."""
        while item := self.row.takeAt(0):
            if old := item.widget():
                old.setParent(None)
        self.text.setText(text)
        self.check.setVisible(toggle is not None)
        self.check.setText(toggle or "")
        self.check.set(checked)
        self.choice, self.names = None, names
        for name in names:
            button = HoverButton(name)
            button.setFixedHeight(RoundButton.SIZE)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _, name=name: self.close_with(name))
            self.row.addWidget(button)
        behind = self.parent().currentWidget()
        behind.setEnabled(False)  # so the keys do nothing until it's closed
        self.raise_()
        self.show()
        self.setFocus()
        self.loop.exec()
        behind.setEnabled(True)
        return self.choice

    def close_with(self, name):
        self.choice = name
        self.hide()

    def hideEvent(self, event):  # also when the window is closed
        self.loop.quit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close_with(None)
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.close_with(self.names[0])

    def mousePressEvent(self, event):
        if not self.card.geometry().contains(event.position().toPoint()):  # clicking away closes it
            self.close_with(None)

    def paintEvent(self, event):
        QPainter(self).fillRect(self.rect(), QColor(17, 24, 39, 110))


class Fade(QVariantAnimation):
    """A number or a color that changes slowly. Calls a function to draw it each time it changes."""

    def __init__(self, parent, value, draw):
        super().__init__(parent)
        self.now = self.goal = value
        self.setDuration(FADE_TIME)
        self.valueChanged.connect(self.step)
        self.draw = draw

    def step(self, value):
        self.now = value
        self.draw()

    def go(self, goal):
        if goal != self.goal:
            self.goal = goal
            self.stop()
            self.blockSignals(True)  # so it doesn't jump while it's being set up
            self.setStartValue(self.now)
            self.setEndValue(goal)
            self.blockSignals(False)
            self.start()

    def jump(self, value):
        self.stop()
        self.now = self.goal = value
        self.draw()


class TextFade(Fade):
    """Text that fades out, changes, and fades back in."""

    def __init__(self, parent, text, draw):
        super().__init__(parent, 1.0, draw)
        self.old = self.text = text

    def change(self, text, animate=True):
        if text != self.text and not animate:
            self.old = self.text = text
            self.jump(1.0)
        elif text != self.text:
            start = self.now
            if start >= 0.5:  # the current text is showing, so it fades out from wherever it is now
                self.old, start = self.text, 1 - start
            self.text = text
            self.jump(start)
            self.go(1.0)

    def shown(self):
        """The text to draw right now, and its opacity."""
        return (self.old, 1 - 2 * self.now) if self.now < 0.5 else (self.text, 2 * self.now - 1)


def mix(old, new, part):
    """A color part of the way from an old one to a new one."""
    return QColor(*(round(a + (b - a) * part) for a, b in zip(old.getRgb(), new.getRgb())))


class Switch(QAbstractButton):
    """An on/off switch with its text beside it."""
    W, H = 34, 20  # the track

    def __init__(self):
        super().__init__()
        self.setCheckable(True)
        self.slide = Fade(self, 0.0, self.update)  # 0 is off, 1 is on
        self.toggled.connect(lambda on: self.slide.go(1.0 if on else 0.0))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # so Enter still picks the first button

    def set(self, on):
        """Sets it without sliding."""
        self.setChecked(on)
        self.slide.jump(1.0 if on else 0.0)

    def sizeHint(self):
        return QSize(self.W + 10 + self.fontMetrics().horizontalAdvance(self.text()), max(self.H, self.fontMetrics().height()))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        top = (self.height() - self.H) / 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(mix(PILL.darker(115), QColor("#111827"), self.slide.now))
        painter.drawRoundedRect(QRectF(0, top, self.W, self.H), self.H / 2, self.H / 2)
        painter.setBrush(Qt.GlobalColor.white)
        painter.drawEllipse(QPointF(self.H / 2 + (self.W - self.H) * self.slide.now, top + self.H / 2), self.H / 2 - 3, self.H / 2 - 3)
        painter.setPen(QColor("#111827"))
        painter.drawText(QRectF(self.W + 10, 0, self.width() - self.W - 10, self.height()),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())


class HoverButton(QPushButton):
    """A text button that slowly gets darker under the mouse."""

    def __init__(self, text, normal=PILL, hover=PILL.darker(108), style=""):
        super().__init__(text)
        self.normal, self.hover, self.style_text = normal, hover, style
        self.fade = Fade(self, normal, self.paint)
        self.paint()

    def paint(self):
        self.setStyleSheet(f"QPushButton {{ {self.style_text} background: {self.fade.now.name()}; }}")

    def enterEvent(self, event):
        self.fade.go(self.hover if self.isEnabled() else self.normal)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.fade.go(self.normal)
        super().leaveEvent(event)


class Card(QWidget):
    """A sign's picture, and two rows over it: what's happening, and how long the sign has been seen."""
    clicked = pyqtSignal()
    PICTURE_W, PICTURE_H = 240, 300  # 4:5, like a real 24x30 inch sign
    RADIUS, GAP = 16, 24  # the same corners as the video, and the space between sections
    ROW, SPACE = 30, 10  # how tall a row is, and the space between the rows and the picture
    SLIDE = 14  # how far text moves when it changes: the old text goes right, and the new text comes from the left

    def __init__(self, parent, scale=1.0):
        super().__init__()
        QWidget.setParent(self, parent)
        self.image: QImage | None = None
        self.crop: QImage | None = None  # the same sign, the way the classifiers get it
        self.show_crop = Fade(self, 0.0, self.update)  # 1 shows the crop instead of the picture
        self.title = TextFade(self, "No sign yet", self.update)
        self.value = TextFade(self, "—", self.update)  # the speed or the time, or a dash if there is none
        self.set_size(round(self.PICTURE_W * scale))
        self.hide()

    def set_size(self, width):
        self.setFixedSize(width, 2 * self.ROW + self.SPACE + round(width * self.PICTURE_H / self.PICTURE_W))
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.draw(painter)

    def draw(self, painter):
        photo = QRectF(self.rect()).adjusted(0, 2 * self.ROW + self.SPACE, 0, 0)
        row = QRectF(0, 0, self.width(), self.ROW)
        self.draw_row(painter, row, "Status", self.title, QColor("#111827"))
        self.draw_row(painter, row.translated(0, self.ROW), "Duration", self.value, QColor("#111827"))
        if self.image is not None:
            path = QPainterPath()
            path.addRoundedRect(photo, self.RADIUS, self.RADIUS)
            painter.setClipPath(path)
            painter.drawImage(photo, self.image)
            if self.crop is not None and self.show_crop.now:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)  # so the pixels can be seen
                painter.setOpacity(self.show_crop.now)
                painter.drawImage(photo, self.crop)
                painter.setOpacity(1)

    def draw_row(self, painter, area, name, value, color):
        """The name on the left, and the value on the right."""
        font = self.font()
        font.setPixelSize(15)
        font.setWeight(QFont.Weight.Medium)
        painter.setFont(font)
        painter.setPen(QColor("#111827"))
        painter.drawText(area, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(color)
        self.draw_value(painter, area, value)

    def draw_value(self, painter, area, value):
        """Text on the right that slides when it changes. It's gray with a red line if it starts with ~."""
        text, part = value.shown()
        wrong, text = text.startswith("~"), text.lstrip("~")
        if wrong:
            painter.setPen(GRAY)
        painter.setOpacity(part)
        move = self.SLIDE * (1 - part) * (1 if value.now < 0.5 else -1)
        area = area.translated(move, 0)
        painter.drawText(area, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
        if wrong:
            size = painter.fontMetrics()
            y = area.center().y() + (size.ascent() - size.descent() - size.capHeight()) / 2  # the middle of the numbers
            painter.setPen(QPen(MISSED, 2, cap=Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(area.right() - size.horizontalAdvance(text) - 3, y), QPointF(area.right() + 3, y))
        painter.setOpacity(1)


class SpeedCard(Card):
    """A row with a title on the left, and a speed on the right with how long it took to read next to it."""
    SPEED_W = 25  # the space for the speed

    def __init__(self, parent, title, width):
        super().__init__(parent)
        self.set_size(width)
        self.name = title
        self.speed_color = QColor("#111827")
        self.time = TextFade(self, "", self.update)
        self.show()

    def set_size(self, width):
        self.setFixedSize(width + self.SLIDE, self.ROW)  # room on the right for the red line and the sliding text
        self.update()

    def draw(self, painter):
        area = QRectF(self.rect()).adjusted(0, 0, -self.SLIDE, 0)
        self.draw_row(painter, area, self.name, self.value, self.speed_color)
        font = self.font()
        font.setPixelSize(13)
        font.setWeight(QFont.Weight.Medium)
        painter.setFont(font)
        painter.setPen(QColor("#111827"))
        self.draw_value(painter, area.adjusted(0, 0, -self.SPEED_W, 0), self.time)


class Title(QWidget):
    """The small gray title over a section of the sidebar. Lines up with the text in the cards."""
    HEIGHT, SPACE, TOP = 20, 28, 4  # SPACE includes the gap under it, and TOP is the extra space over the first one

    def __init__(self, parent, text, width):
        super().__init__()
        QWidget.setParent(self, parent)
        self.text = text
        self.setFixedSize(width, self.HEIGHT)
        self.show()

    def paintEvent(self, event):
        painter = QPainter(self)
        font = self.font()
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.Medium)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1)  # about 8%, so the capitals aren't cramped
        painter.setFont(font)
        painter.setPen(QColor("#6b7280"))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text)


class RoundButton(QAbstractButton):
    """A round button with a play, pause, next, previous, sign, clip, pixels, eye, search or menu icon."""
    SIZE = 40

    def __init__(self, shape, tip=""):
        super().__init__()
        self.shape, self.on = shape, False
        self.switch = Fade(self, 0.0, self.update)  # 1 shows the button's second icon
        self.setToolTip(tip)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the keys have their own shortcuts
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.fade = Fade(self, PILL, self.update)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        self.fade.go(PILL.darker(108) if self.underMouse() else PILL)
        painter.setBrush(self.fade.now)
        painter.drawEllipse(self.rect())
        painter.setBrush(QColor("#111827"))
        if self.shape == "pause":
            painter.drawRoundedRect(QRectF(13, 12, 5, 16), 1.5, 1.5)
            painter.drawRoundedRect(QRectF(22, 12, 5, 16), 1.5, 1.5)
        elif self.shape in ("next", "previous"):
            if self.shape == "previous":  # the same icon, flipped
                painter.translate(self.SIZE, 0)
                painter.scale(-1, 1)
            painter.drawPolygon(QPolygonF([QPointF(13, 13), QPointF(13, 27), QPointF(23.5, 20)]))
            painter.drawRoundedRect(QRectF(24, 13, 3, 14), 1, 1)
        elif self.shape == "search":  # a magnifying glass
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#111827"), 2.5, cap=Qt.PenCapStyle.RoundCap))
            painter.drawEllipse(QPointF(18.5, 18.5), 6, 6)
            painter.drawLine(QPointF(23, 23), QPointF(27.5, 27.5))
        elif self.shape == "sign":  # a road sign on a post
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#111827"), 2.5, cap=Qt.PenCapStyle.RoundCap))
            painter.drawRoundedRect(QRectF(14.5, 11, 11, 12), 2.5, 2.5)
            painter.drawLine(QPointF(20, 23), QPointF(20, 29))
        elif self.shape == "clip":  # scissors
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#111827"), 2.5, cap=Qt.PenCapStyle.RoundCap))
            for side in (1, -1):  # each half is the other one, flipped
                painter.drawEllipse(QPointF(20 + side * 5, 25.5), 2.75, 2.75)
                painter.drawLine(QPointF(20 + side * 3.5, 22.5), QPointF(20 - side * 4.5, 11.5))
        elif self.shape == "pixels":  # a checkerboard, or a camera when it's on
            painter.setOpacity(1 - self.switch.now)
            for row in range(3):
                for column in range(3):
                    if (row + column) % 2 == 0:
                        painter.drawRect(QRectF(12.5 + 5 * column, 12.5 + 5 * row, 5, 5))
            painter.setOpacity(self.switch.now)
            painter.drawRoundedRect(QRectF(16.5, 12, 7, 6), 2, 2)
            painter.drawRoundedRect(QRectF(11, 14.5, 18, 13), 3, 3)
            painter.setBrush(self.fade.now)  # the lens
            painter.drawEllipse(QPointF(20, 21), 4, 4)
        elif self.shape == "eye":  # an eye, crossed out when it's on
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#111827"), 2.2, cap=Qt.PenCapStyle.RoundCap, join=Qt.PenJoinStyle.RoundJoin))
            eye = QPainterPath(QPointF(10.5, 20))
            eye.quadTo(QPointF(20, 9.5), QPointF(29.5, 20))
            eye.quadTo(QPointF(20, 30.5), QPointF(10.5, 20))
            painter.drawPath(eye)
            painter.drawEllipse(QPointF(20, 20), 3, 3)
            painter.setOpacity(self.switch.now)
            painter.setPen(QPen(self.fade.now, 6, cap=Qt.PenCapStyle.RoundCap))  # a gap beside the line
            painter.drawLine(QPointF(13, 11), QPointF(27, 29))
            painter.setPen(QPen(QColor("#111827"), 2.2, cap=Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(13, 11), QPointF(27, 29))
        elif self.shape == "menu":  # a house
            painter.setPen(QPen(QColor("#111827"), 2, join=Qt.PenJoinStyle.RoundJoin))
            painter.drawPolygon(QPolygonF([QPointF(12, 20), QPointF(20, 12.5), QPointF(28, 20)]))
            painter.drawRect(QRectF(15, 20, 3, 7))
            painter.drawRect(QRectF(22, 20, 3, 7))
            painter.drawRect(QRectF(15, 20, 10, 2))
        else:
            painter.drawPolygon(QPolygonF([QPointF(16, 12.5), QPointF(16, 27.5), QPointF(28, 20)]))


class Timeline(QWidget):
    """The scrub bar, with what YOLO saw on the line, and what the classifiers read above it."""
    moved = pyqtSignal(int, arguments=["frame"])
    edited = pyqtSignal(object, arguments=["mark"])
    resized = pyqtSignal(object, object, arguments=["mark", "old"])
    MARGIN, BAR_Y, HANDLE = 12, 32, 8  # HANDLE is the size of the circle
    SIGN_MARK = 6  # real signs are tall enough for the quarters
    SIGN_Y = 9  # where the classifiers' bars are

    def __init__(self, frame_count, fps, marks):
        super().__init__()
        self.last, self.fps, self.marks = max(frame_count - 1, 1), fps, marks
        self.frame, self.dragging, self.pressed = 0, False, None
        self.edge: tuple | None = None  # the end of a sign that is being dragged: its mark, which end, and its old span
        self.old: dict = {}  # each sign's colors before the last change
        self.blend = Fade(self, 1.0, self.update)
        self.reads = Fade(self, 0.0, self.update)  # 1 shows what the classifiers read
        self.left, self.span = 0.0, float(self.last)  # the first frame on screen, and how many frames fit
        self.setFixedHeight(50)
        self.setMouseTracking(True)

    def colors(self, mark):
        """A sign's colors right now: YOLO's, then each classifier's."""
        old = self.old.get(mark["key"], mark["colors"])
        return [mix(a, b, self.blend.now) for a, b in zip(old, mark["colors"])]

    def set_marks(self, marks):
        self.old = {m["key"]: self.colors(m) for m in self.marks if "colors" in m}
        self.marks = marks
        self.blend.jump(0.0)
        self.blend.go(1.0)

    def x(self, frame):
        return self.MARGIN + (frame - self.left) / self.span * (self.width() - 2 * self.MARGIN)

    def frame_at(self, x):
        part = (x - self.MARGIN) / (self.width() - 2 * self.MARGIN)
        return round(self.left + min(max(part, 0), 1) * self.span)

    def scroll_to(self, left):
        self.left = min(max(left, 0), self.last - self.span)
        self.update()

    def on_screen(self):
        return self.left <= self.frame <= self.left + self.span

    def set_frame(self, frame, jumped):
        """Moves the scrub circle. The timeline follows it, unless you scrolled away from it."""
        follow = jumped or self.on_screen()
        self.frame = frame
        if follow and not self.on_screen():
            self.scroll_to(frame - self.span / 2)
        self.update()

    def wheelEvent(self, event):
        """Scrolling up or down zooms at the mouse. Scrolling sideways, or with Shift, moves the timeline."""
        sideways, up = event.angleDelta().x(), event.angleDelta().y()
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            sideways, up = sideways + up, 0
        if abs(sideways) > abs(up):
            self.scroll_to(self.left - sideways / 1200 * self.span)
        else:
            part = min(max((event.position().x() - self.MARGIN) / (self.width() - 2 * self.MARGIN), 0), 1)
            middle = self.left + part * self.span  # stays under the mouse
            self.span = min(max(self.span / 1.0015 ** up, min(MOST_ZOOM * self.fps, self.last)), self.last)
            self.scroll_to(middle - part * self.span)
        event.accept()

    def mark_at(self, point):
        """The closest marker under the mouse, if any."""
        def away(mark):
            return max(self.x(mark["frame"]) - point.x(), point.x() - self.x(mark.get("end", mark["frame"])), 0)
        near = [m for m in self.marks if away(m) <= 8 and abs(self.y(m) - point.y()) <= 8]
        return min(near, key=lambda mark: (away(mark), mark["type"] == OTHER), default=None)  # real signs go first

    def edge_at(self, point):
        """The end of a sign under the mouse, if its bar is wide enough to grab."""
        ends = [(abs(self.x(mark[end]) - point.x()), index, mark, end) for index, mark in enumerate(self.marks)
                if mark["type"] == SIGN and self.x(mark["end"]) - self.x(mark["frame"]) > 24
                and abs(self.SIGN_Y - point.y()) <= 8 for end in ("frame", "end")]
        near = min(ends, default=None)
        return near[2:] if near and near[0] <= 8 else None

    def y(self, mark):
        return self.SIGN_Y if mark["type"] == SIGN else self.BAR_Y

    def go(self, frame):
        self.frame = frame
        self.update()
        self.moved.emit(frame)

    def cursor_at(self, point):
        """Arrows over the end of a sign, an open hand over the scrub circle, and the normal arrow anywhere else."""
        if self.edge_at(point):
            return Qt.CursorShape.SizeHorCursor
        on_handle = math.hypot(self.x(self.frame) - point.x(), self.BAR_Y - point.y()) <= self.HANDLE + 2
        return Qt.CursorShape.OpenHandCursor if on_handle else Qt.CursorShape.ArrowCursor

    def contextMenuEvent(self, event):
        mark = self.mark_at(event.pos())
        if mark:
            self.edited.emit(mark)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x, mark = event.position().x(), self.mark_at(event.position())
        edge = self.edge_at(event.position())
        if edge:
            mark, end = edge
            self.edge = (mark, end, [mark["frame"], mark["end"]])
            self.dragging = True
            return self.go(mark[end])
        self.pressed = x
        self.setCursor(Qt.CursorShape.ClosedHandCursor)  # grabbing, until the mouse is let go
        from_handle = abs(self.x(self.frame) - x)
        if mark and (mark["type"] == SIGN or abs(self.x(mark["frame"]) - x) < from_handle):
            self.go(mark["frame"])
        elif from_handle > self.HANDLE:  # pressing the scrub circle itself only starts a drag
            self.dragging = True
            self.go(self.frame_at(x))

    def mouseMoveEvent(self, event):
        x = event.position().x()
        if self.edge:
            mark, end, _ = self.edge
            frame = self.frame_at(x)
            mark[end] = min(frame, mark["end"] - 1) if end == "frame" else max(frame, mark["frame"] + 1)
            return self.go(mark[end])
        if self.pressed is None:  # only moving over it
            self.setCursor(self.cursor_at(event.position()))
        elif self.dragging or abs(x - self.pressed) > 4:
            self.dragging = True
            self.go(self.frame_at(x))

    def mouseReleaseEvent(self, event):
        self.pressed = None
        if self.dragging:
            self.dragging = False
            self.go(self.frame)
        if self.edge:
            (mark, _, old), self.edge = self.edge, None
            if old != [mark["frame"], mark["end"]]:
                self.resized.emit(mark, old)
        self.setCursor(self.cursor_at(event.position()))

    def event(self, event):
        if event.type() == QEvent.Type.ToolTip:
            mark = self.mark_at(event.pos())
            text = ""
            if mark:
                text = str(MARK_NAMES.get(mark["type"], mark["type"].replace("_", " ").title()))
                if mark["type"] == SIGN:
                    text = f"Sign {mark['sign']['id']}"
                if "speed" in mark:
                    text += f"\nSpeed limit: {mark['speed']}"
                if "note" in mark:
                    text += f"\n{mark['note']}"
                text += f"\nTime: {clock(mark['frame'] / self.fps)}"
            QToolTip.showText(event.globalPos(), text, self)
            return True
        return super().event(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        reach = self.HANDLE - 2.5  # the line goes a little past the first and last frames, as far as the handle does
        start, end, y = self.MARGIN - reach, self.width() - self.MARGIN + reach, self.BAR_Y
        now = self.x(self.frame)
        painter.setPen(QPen(QColor("#e5e7eb"), 5, cap=Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(start, y), QPointF(end, y))
        painter.setPen(QPen(GRAY, 5, cap=Qt.PenCapStyle.RoundCap))
        if now > start:
            painter.drawLine(QPointF(start, y), QPointF(min(now, end), y))
        painter.setPen(QPen(Qt.GlobalColor.white, 1.5))  # a thin white edge keeps close spans and circles apart
        for mark in sorted(self.marks, key=lambda mark: mark["type"] == "bookmark"):  # bookmarks are on top
            if mark["type"] == SIGN and "seen" not in mark:
                continue
            painter.setBrush(self.colors(mark)[0] if "colors" in mark else MARK_COLORS.get(mark["type"], GRAY))
            left, right = self.x(mark["frame"]) - 3, self.x(mark.get("end", mark["frame"])) + 3
            painter.drawRoundedRect(QRectF(left, y - 4, right - left, 8), 4, 4)
        for mark in self.marks:
            if mark["type"] != SIGN:
                continue
            hidden = "seen" not in mark  # only an outline
            painter.setPen(QPen(GRAY, 1.5) if hidden else QPen(Qt.GlobalColor.white, 1.5))
            painter.setBrush(Qt.GlobalColor.white if hidden else self.colors(mark)[0])  # YOLO's color, under the classifiers'
            tall = self.SIGN_MARK - hidden  # half the height
            left, right = self.x(mark["frame"]) - tall, self.x(mark["end"]) + tall
            bar = QRectF(left, self.SIGN_Y - tall, right - left, 2 * tall)
            painter.drawRoundedRect(bar, tall, tall)
            if "colors" in mark:  # which classifiers read this sign right
                painter.save()
                painter.setOpacity(self.reads.now)
                path = QPainterPath()
                path.addRoundedRect(bar, tall, tall)
                painter.setClipPath(path)
                columns = 4 if bar.width() >= 3 * bar.height() else 2  # side by side, or four quarters if it's close to a circle
                extra = tall / 2 if columns == 4 else 0  # the ends are longer, because their corners are cut off
                part_w, part_h = (bar.width() - 2 * extra) / columns, bar.height() * columns / 4
                for place, color in enumerate(self.colors(mark)[1:]):
                    part = QRectF(left + extra + place % columns * part_w, bar.top() + place // columns * part_h, part_w, part_h)
                    painter.fillRect(part.adjusted(-extra if place == 0 else 0, 0, extra if place == 3 else 0, 0), color)
                painter.restore()
                painter.setBrush(Qt.BrushStyle.NoBrush)  # the white edge, drawn again on top
                painter.drawRoundedRect(bar, tall, tall)
        painter.setPen(QPen(Qt.GlobalColor.white, 1.5))
        painter.setBrush(DARK)
        painter.drawEllipse(QPointF(now, y), self.HANDLE, self.HANDLE)


class Viewer(QWidget):
    """The cards in a sidebar on the right, or under the video in a tall window, and the white bar at the bottom."""
    closed = pyqtSignal()

    def __init__(self, drive, version, loading, modal):
        super().__init__()
        video = DRIVES / drive / "road.mp4"
        self.drive, self.loading, self.modal = drive, loading, modal
        self.video = cv2.VideoCapture(str(video))
        self.fps = self.video.get(cv2.CAP_PROP_FPS)
        self.count = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_size = QSize(int(self.video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.gps = load_gps(video)
        self.marks = load_marks(video, self.count)  # without the real signs
        self.labels = load_labels()
        self.real_signs = self.labels["signs"]
        self.boxes = []
        self.span_start: int | None = None  # where the sign being labeled starts
        self.clip_start: int | None = None
        self.honda = sorted((m for m in self.marks if m["type"] == HONDA), key=lambda m: m["frame"])
        self.honda_frames = [m["frame"] for m in self.honda]
        self.dash = load_dash(video)  # what Honda's dash really showed, blanks too
        if self.dash:
            self.honda_frames = [f for f, speed in zip(*self.dash) if speed]
        self.marks = [m for m in self.marks if m["type"] != HONDA]  # not on the timeline
        self.frame, self.image = -1, None
        self.target, self.sign_shown = 0, None
        self.found = None  # the last sign that was found
        self.show_reads = False  # the classifiers stay hidden until they're asked for
        self.last_read = {}  # where clicking each speed card last went

        self.button = RoundButton("pause")
        self.previous_button = RoundButton("previous", "Previous event (Left arrow)")
        self.next_button = RoundButton("next", "Next event (Right arrow)")
        self.button.clicked.connect(self.toggle)
        self.previous_button.clicked.connect(self.previous_event)
        self.next_button.clicked.connect(self.next_event)
        self.shortcuts = []
        for key, action in [(Qt.Key.Key_Space, self.toggle), (Qt.Key.Key_Left, self.previous_event),
                            (Qt.Key.Key_Right, self.next_event),
                            ("Shift+Left", lambda: self.skip(-SKIP)), ("Shift+Right", lambda: self.skip(SKIP)),
                            (Qt.Key.Key_C, self.sign_start),
                            (Qt.Key.Key_H, self.honda_start), (Qt.Key.Key_S, self.add_sign), (Qt.Key.Key_G, self.add_clip),
                            (Qt.Key.Key_Escape, self.escape), (Qt.Key.Key_F, lambda: self.show_search(True)),
                            (Qt.Key.Key_V, self.change_version), (Qt.Key.Key_R, self.change_reads)]:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setAutoRepeat(False)  # holding it down counts once
            shortcut.activated.connect(action)
            self.shortcuts.append(shortcut)
        self.timeline = Timeline(self.count, self.fps, [])
        self.timeline.moved.connect(self.scrub)
        self.timeline.edited.connect(self.edit_mark)
        self.timeline.resized.connect(lambda mark, old: self.set_span(mark["sign"], old, [mark["frame"], mark["end"]]))
        pill = f"background: {PILL.name()}; border: none; border-radius: {RoundButton.SIZE // 2}px;"
        self.time, self.hint = QLabel(), QLabel()
        for label in (self.time, self.hint):
            label.setFixedHeight(RoundButton.SIZE)
            label.setStyleSheet(f"QLabel {{ {pill} padding: 0 16px; }}")
        self.box_fade = Fade(self, BLUE, self.update)
        self.speed = 1
        self.speed_button = HoverButton("1x", style=f"{pill} padding: 0 10px; font-weight: 600;")
        self.speed_button.setMinimumWidth(RoundButton.SIZE)
        self.speed_button.setFixedHeight(RoundButton.SIZE)
        self.speed_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.speed_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.speed_button.setToolTip("Playback speed")
        self.speed_button.clicked.connect(self.change_speed)
        self.search = QLineEdit()  # only as big as the button inside it, until it's opened
        self.search_button = RoundButton("search", "Find a sign by its ID (F)")
        self.search_button.setParent(self.search)
        self.search_button.clicked.connect(lambda: self.show_search(not self.searching()))
        self.search.setFixedSize(RoundButton.SIZE, RoundButton.SIZE)
        self.search.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.search.setStyleSheet(f"QLineEdit {{ {pill} padding: 0 14px 0 {RoundButton.SIZE}px; }}")
        self.search.setValidator(QIntValidator(1, 9999, self))
        self.search.returnPressed.connect(self.find_id)
        self.sign_button = RoundButton("sign", "Label a real sign: press when you can first see it, and again when it's gone (S)")
        self.sign_button.clicked.connect(self.add_sign)
        self.clip_button = RoundButton("clip", "Save a clip: press where it starts, and again where it ends (G)")
        self.clip_button.clicked.connect(self.add_clip)
        self.crop_button = RoundButton("pixels", "Switch to processed view")
        self.crop_button.clicked.connect(self.change_crop)
        self.reads_button = RoundButton("eye", "Show classifier results (R)")
        self.reads_button.clicked.connect(self.change_reads)
        self.menu_button = RoundButton("menu", "Back to the menu")
        self.menu_button.clicked.connect(self.closed)
        self.bar = QWidget(self)
        column = QVBoxLayout(self.bar)  # the timeline on top, the controls under it
        side = EDGE + Timeline.HANDLE - Timeline.MARGIN  # so the handle stops at the edge, like everything else
        column.setContentsMargins(side + 6, EDGE - 3, side, EDGE)  # starts a little inside the video's left edge
        column.setSpacing(0)
        column.addWidget(self.timeline)
        row = QHBoxLayout()
        row.setContentsMargins(EDGE - side, 0, EDGE - side, 0)  # lines up with the ends of the timeline
        row.setSpacing(12)
        for button in (self.previous_button, self.button, self.next_button):
            row.addWidget(button)
        for widget in (self.time, self.speed_button, self.hint):
            row.addWidget(widget)
        self.hint.setMinimumWidth(1)  # gets cut off in a small window, so it never pushes the buttons
        self.hint.hide()
        row.addStretch()
        for widget in (self.sign_button, self.clip_button, self.crop_button, self.reads_button, self.search, self.menu_button):
            row.addWidget(widget)
        column.addLayout(row)
        self.sidebar, self.cards = QScrollArea(self), QWidget()  # scrolls if the cards don't fit
        self.sidebar.setWidget(self.cards)
        self.sidebar.setFrameShape(QScrollArea.Shape.NoFrame)
        self.sidebar.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sidebar.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # so the arrow keys still move through the video
        self.sidebar.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: white; }")
        self.sign = Card(self.cards, scale=212 / Card.PICTURE_W)
        self.sign.show()
        self.small_cards = [SpeedCard(self.cards, title, self.sign.width()) for title in ("Honda Sensing (Ref)", *CLASSIFIERS)]
        self.honda_card, *self.classifier_cards = self.small_cards
        for card in self.classifier_cards:
            card.hide()
        self.sign_caption = Title(self.cards, "SIGN DETECTION", self.sign.width())
        self.caption = Title(self.cards, "SPEED READINGS", self.sign.width())
        for card, color in zip(self.small_cards, SOURCE_COLORS.values()):
            card.speed_color = color
        for card, action, tip in [(self.sign, self.sign_start, "Go to where this sign first appears (C)"),
                                  *((card, partial(self.next_read, source), "Go to its next change (hold Shift to go back)")
                                    for card, source in zip(self.small_cards, SOURCE_COLORS))]:
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            card.setToolTip(tip)
            card.clicked.connect(action)

        self.set_playing(True)
        self.set_version(version)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(round(1000 / self.fps))

    def toggle(self):
        if not self.playing and self.frame >= self.count - 1:
            self.jump(0)  # play again from the start
        self.set_playing(not self.playing)

    def change_speed(self):
        self.speed = self.speed % 8 + 1  # 1 to 8, then back to 1
        self.speed_button.setText(f"{self.speed}x")

    def set_version(self, version):
        self.version = version
        boxes = load_boxes(results_file(self.drive, version))
        self.signs = without_flickers(boxes)
        # The sign picture only uses whole signs
        self.whole, before = whole_signs(self.signs), whole_signs(boxes)
        # Each guess was for the surest whole sign in its frame, so it only counts if that sign isn't a flicker
        keep = {frame for frame, signs in self.whole.items() if signs[0] == before[frame][0]}
        self.guesses = load_guesses(VERSIONS / version / "drives" / f"{self.drive}_speeds.csv", keep)
        self.detected = {"honda": []}  # filled in by update_marks
        for source, (frames, answers) in self.guesses.items():
            self.detected[source] = detect(source, frames, answers, self.fps)
        self.sign_frames = sorted(self.whole)
        self.seen_frames = sorted(self.signs)
        self.sign_shown = None
        self.update_marks()

    def change_version(self):
        """Shows the next version's results at the same spot in the video."""
        ready = [v for v in version_names() if results_file(self.drive, v).exists()]
        if ready and ready != [self.version]:
            place = ready.index(self.version) if self.version in ready else -1
            self.set_version(ready[(place + 1) % len(ready)])
            self.jump(max(self.now(), 0))

    def update_marks(self):
        """Puts the real signs on the timeline, and checks which ones this version found."""
        marks, seen_total, total = [], 0, 0
        for sign in self.real_signs:
            for place, (start, end) in enumerate(sign_spans(sign, self.drive, self.gps, self.fps)):
                if self.drive in sign.get("hidden", []):  # too dark to see, so it doesn't count
                    marks.append({"type": SIGN, "frame": start, "end": end, "speed": sign["speed"], "color": GRAY,
                                  "note": HIDE, "sign": sign})
                    continue
                seen = bisect_right(self.seen_frames, end) - bisect_left(self.seen_frames, start)
                part = seen / (end - start + 1)
                seen_total, total = seen_total + seen, total + end - start + 1
                color = MISSED if seen == 0 else PARTLY if part < GOOD else MARK_COLORS[SIGN]
                note = f"Missed by {self.version}" if seen == 0 else f"Seen by {self.version} for {part:.0%} of the time"
                marks.append({"type": SIGN, "frame": start, "end": end, "speed": sign["speed"], "color": color,
                              "note": note, "seen": seen, "sign": sign, "key": (sign["id"], place)})
        counted = [m for m in marks if "seen" in m]
        self.match_honda(counted)
        self.find_lit(counted)
        for mark in counted:
            mark["right"] = [self.answer(source, mark["frame"], mark["end"]) == str(mark["speed"]) for source in CLASSIFIERS.values()]
            mark["colors"] = [mark["color"], *(SOURCE_COLORS[source] if right else WRONG for source, right in zip(CLASSIFIERS.values(), mark["right"]))]
        found = sum(m["seen"] > 0 for m in counted)
        title = f"{TITLE} - {self.drive.title()} - {self.version} - {self.video_size.width()}x{self.video_size.height()} at {self.fps:.0f} fps"
        if counted:
            title += f" - Signs found: {found}/{len(counted)} - Spans seen: {seen_total / total:.0%}"
        self.setWindowTitle(title)
        self.timeline.set_marks(self.marks + marks)
        # Where skipping lands: a few seconds before each event
        self.stops = sorted({self.before(m["frame"]) for m in self.timeline.marks})
        self.timeline.marks = self.others() + self.timeline.marks  # drawn first, so they're behind the rest
        self.timeline.update()
        self.show_seen(self.frame)
        self.show_detected(self.frame)
        self.update()

    def match_honda(self, counted):
        """Looks ahead, so Honda's card shows each reading from when its sign comes into view. Honda reads it later."""
        found, used = [], set()
        for m in self.honda:
            near = [s for s in counted if s["frame"] not in used and s["frame"] <= m["frame"] <= s["end"] + HONDA_WAIT * self.fps]
            frame = m["frame"]
            if near:  # a sign with the same speed first, then the one that ended closest to the reading
                frame = min(near, key=lambda s: (s["speed"] != m["speed"], abs(m["frame"] - s["end"])))["frame"]
                used.add(frame)
            found.append({"type": DETECTED, "source": "honda", "frame": frame, "speed": m["speed"]})
        self.detected["honda"] = sorted(found, key=lambda m: m["frame"])

    def others(self):
        """Marks for everything this version saw outside the real signs' spans, the same times its boxes are blue."""
        marks = []
        for place, frame in enumerate(self.seen_frames):
            if self.is_real(place):
                continue
            if marks and frame - marks[-1]["end"] <= SEEN_FOR * self.fps:
                marks[-1]["end"] = frame
            else:
                marks.append({"type": OTHER, "frame": frame, "end": frame, "note": f"Seen by {self.version}"})
        return marks

    def pick(self, sign=None, first=()):
        """Shows the sign menu. Returns the text that was picked, or None."""
        menu = QMenu(self)
        for text in first:
            menu.addAction(text)
        if first:
            menu.addSeparator()
        if sign:
            title = menu.addAction(f"Sign {sign['id']}")
            if title:
                title.setEnabled(False)
            for text in (FROM, UNTIL):
                menu.addAction(text)
            action = menu.addAction(HIDE)
            if action:
                action.setCheckable(True)
                action.setChecked(self.drive in sign.get("hidden", []))
            menu.addSeparator()
        for speed in range(15, 75, 5):
            action = menu.addAction(str(speed))
            if action and sign and sign["speed"] == speed:
                action.setCheckable(True)
                action.setChecked(True)
        if sign:
            menu.addSeparator()
            menu.addAction(DELETE)
        return self.open_menu(menu)

    def open_menu(self, menu):
        place = self.mapToGlobal(self.bar.geometry().topLeft())
        place.setX(place.x() + (self.width() - menu.sizeHint().width()) // 2)
        place.setY(place.y() - menu.sizeHint().height() - 20)
        choice = menu.exec(place)
        return choice.text() if choice else None

    def spot(self, frame):
        """Where the car is at a frame."""
        assert self.gps is not None
        place = max(bisect_right(self.gps[:, 0].tolist(), frame) - 1, 0)
        _, latitude, longitude, heading = self.gps[place].tolist()
        return {"latitude": latitude, "longitude": longitude, "heading": heading}

    def add_sign(self):
        """The first press is where a real sign can first be seen, and the second is where it's gone."""
        if self.gps is None or not len(self.gps):
            self.modal.ask("This drive has no road_gps.csv.\nRun tools/annotations.py first.", ["OK"])
            return
        if self.span_start is None:
            self.cancel()
            self.span_start = self.frame
            self.show_hint("Press S when the sign is gone, or Esc to cancel")
            return
        start, end = sorted((self.span_start, self.frame))
        if start == end:
            return
        playing = self.playing
        self.set_playing(False)
        fixes = {}  # signs already labeled at this time
        for mark in self.timeline.marks:
            if mark["type"] == SIGN and mark["frame"] <= end and start <= mark["end"]:
                fixes[f"Fix sign {mark['sign']['id']} ({mark['speed']})"] = mark
        choice = self.pick(first=list(fixes))
        if choice in fixes:
            mark = fixes[choice]
            self.set_span(mark["sign"], [mark["frame"], mark["end"]], [start, end])
        elif choice:
            self.real_signs.append({"id": self.labels["next_id"], "speed": int(choice), "start": self.spot(start), "end": self.spot(end),
                                    "spans": {self.drive: [[start, end]]}})
            self.labels["next_id"] += 1
            save_yaml(SIGNS, self.labels)
            self.update_marks()
        if choice:
            self.cancel()
        self.set_playing(playing)

    def show_hint(self, text):
        self.hint.setText(text)
        self.hint.show()

    def cancel(self):
        """Stops labeling a sign or making a clip."""
        self.span_start = self.clip_start = None
        self.hint.hide()

    def add_clip(self):
        """The first press is where a clip starts. The second is where it ends, and asks how and where to save it."""
        if not shutil.which("ffmpeg"):
            self.modal.ask("Install ffmpeg to save clips.", ["OK"])
            return
        if self.clip_start is None:
            self.cancel()
            self.clip_start = self.frame
            self.show_hint("Press G where the clip ends, or Esc to cancel")
            return
        start, end = sorted((self.clip_start, self.frame))
        if start == end:
            return
        playing = self.playing
        self.set_playing(False)
        choice = self.modal.ask("Save this clip as", [*CLIPS, "Both", "Cancel"], toggle="Include controls")  # off each time
        controls = self.modal.check.isChecked()
        kinds = list(CLIPS) if choice == "Both" else [choice] if choice in CLIPS else []
        if kinds:
            first = kinds[0].lower()
            name = f"{self.drive} {self.version} {clock(start / self.fps).replace(':', '-')}.{first}"
            file, _ = QFileDialog.getSaveFileName(self, "Save clip", str(Path.home() / "Downloads" / name), f"{kinds[0]} (*.{first})")
            files = {kind: Path(file).with_suffix(f".{kind.lower()}") for kind in kinds} if file else {}
            other = files[kinds[-1]] if len(files) > 1 else None  # the save window only checked the first one
            if files and (not (other and other.exists()) or self.modal.ask(f"{other.name} already exists.", ["Replace", "Cancel"]) == "Replace"):
                self.cancel()
                self.save_clip(files, start, end, controls)
        self.set_playing(playing)

    def save_clip(self, files, start, end, controls=False):
        """Draws each frame and sends it to ffmpeg. The timeline only shows the clip. Without controls, the clip stops
        under the timeline. With them, it goes down to the buttons, and the pause button shows, as if it were playing."""
        fades = [self.box_fade, self.sign.title, self.sign.value,
                 *(card.value for card in self.small_cards), *(card.time for card in self.small_cards)]
        back, view = self.frame, (self.timeline.left, self.timeline.span)
        self.timer.stop()
        for shortcut in self.shortcuts:  # so the keys do nothing until it's done (the cover stops the mouse)
            shortcut.setEnabled(False)
        self.loading.start("Saving clip 0%")
        self.timeline.left, self.timeline.span = start, end - start
        self.find_sign(start)
        if controls:
            self.button.shape = "pause"
            height, margin = self.bar.geometry().bottom() + 1, 0  # down to the bottom of the buttons, not the empty space under them
        else:
            height, margin = self.bar.y() + self.timeline.geometry().bottom() + 1, 10  # everything above the buttons
        ratio = self.devicePixelRatioF()
        wide, tall = (math.ceil(size * ratio / 2) * 2 for size in (self.width(), height + margin))  # videos need even sizes
        # Only replaces old files when it's finished
        parts = {kind: file.with_name(f"{file.stem}.part{file.suffix}") for kind, file in files.items()}
        outputs = [word for kind, part in parts.items() for word in (*CLIPS[kind], str(part))]
        ffmpeg = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{wide}x{tall}",
                                   "-r", str(self.fps), "-i", "-", *outputs],
                                  stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert ffmpeg.stdin and ffmpeg.stderr
        with suppress(OSError):  # ffmpeg stopped early
            for frame in range(start, end + 1):
                picture = self.read(frame)
                if picture is None or not self.isVisible():  # the window was closed
                    break
                self.show_frame(frame, picture)
                for fade in fades:  # changes at the video's speed, not at the speed it saves
                    if fade.state() != QVariantAnimation.State.Stopped:
                        fade.pause()
                        fade.setCurrentTime(FADE_TIME if frame == start else fade.currentTime() + round(1000 / self.fps))
                image = QImage(wide, tall, QImage.Format.Format_RGB32)
                image.fill(Qt.GlobalColor.white)
                image.setDevicePixelRatio(ratio)
                self.render(image, QPoint(), QRegion(0, 0, self.width(), height))
                bits = image.constBits()
                assert bits
                ffmpeg.stdin.write(bits.asstring(image.sizeInBytes()))
                self.loading.text = f"Saving clip {(frame - start) * 100 // (end - start)}%"
                QApplication.processEvents()
        closed = not self.isVisible()
        if closed:
            ffmpeg.kill()
        _, error = ffmpeg.communicate()
        for kind, part in parts.items():
            if ffmpeg.returncode == 0:
                part.replace(files[kind])
            else:
                part.unlink(missing_ok=True)
        if closed:
            return
        self.timeline.left, self.timeline.span = view
        self.loading.stop()
        for shortcut in self.shortcuts:
            shortcut.setEnabled(True)
        for fade in fades:
            fade.resume()
        self.jump(back)
        self.timer.start()
        if ffmpeg.returncode:
            self.modal.ask("The clip wasn't saved.\n\n" + (error.decode(errors="replace").strip().splitlines() or ["ffmpeg stopped."])[0], ["OK"])

    def searching(self):
        return self.search.width() > RoundButton.SIZE

    def show_search(self, show):
        """Opens the button into a box for typing a sign ID, or closes it."""
        self.search.clear()
        self.search.setPlaceholderText("Sign ID" if show else "")
        self.search.setFixedWidth(140 if show else RoundButton.SIZE)
        if show:
            self.search.setFocus()
        else:
            self.search.clearFocus()  # or it would keep catching the keys

    def find_id(self):
        """Goes to the start of the sign with the ID that was typed."""
        for mark in self.timeline.marks:
            if mark["type"] == SIGN and mark["sign"]["id"] == int(self.search.text()):
                self.show_search(False)
                return self.jump(mark["frame"])
        self.search.clear()
        self.search.setPlaceholderText("Not found")

    def escape(self):
        if self.searching():
            self.show_search(False)
        else:
            self.cancel()

    def mousePressEvent(self, event):
        self.show_search(False)  # clicking away closes it

    def edit_mark(self, mark):
        if mark["type"] == SIGN:
            self.edit_sign(mark)
        elif mark["type"] == "bookmark":
            menu = QMenu(self)
            menu.addAction("Delete bookmark")
            if self.open_menu(menu):
                self.delete_bookmark(mark)

    def delete_bookmark(self, mark):
        """Deletes a bookmark from the annotations file. Running annotations.py again brings it back."""
        file = DRIVES / self.drive / "road_annotations.yaml"
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
        data["annotations"].remove(mark)
        save_yaml(file, data)
        self.marks.remove(mark)
        self.update_marks()

    def set_span(self, sign, old, new):
        """Changes when a sign can be seen, on this drive only."""
        spans = sign["spans"].setdefault(self.drive, [])
        if old in spans:
            spans.remove(old)
        spans.append(new)
        save_yaml(SIGNS, self.labels)
        self.update_marks()

    def edit_sign(self, mark):
        """Changes a real sign's speed, or when it can be seen on this drive, or deletes it."""
        sign, choice = mark["sign"], self.pick(mark["sign"])
        if choice is None:
            return
        if choice == DELETE:
            self.real_signs[:] = [s for s in self.real_signs if s is not sign]
        elif choice == HIDE:  # picking it again undoes it
            hidden = sign.setdefault("hidden", [])
            hidden.remove(self.drive) if self.drive in hidden else hidden.append(self.drive)
        elif choice in (FROM, UNTIL):
            old = [mark["frame"], mark["end"]]
            new = [self.frame, old[1]] if choice == FROM else [old[0], self.frame]
            return self.set_span(sign, old, new) if new[0] < new[1] else None
        else:
            sign["speed"] = int(choice)
        save_yaml(SIGNS, self.labels)
        self.update_marks()

    def set_playing(self, playing):
        self.playing = playing
        self.button.shape = "pause" if playing else "play"
        self.button.setToolTip("Pause (Space)" if playing else "Play (Space)")
        self.button.update()

    def scrub(self, frame):
        self.show_search(False)
        self.jump(frame)

    def jump(self, frame):
        self.target = frame  # only the newest jump is kept, so dragging never lags behind

    def before(self, frame):
        """A few seconds before a frame."""
        return max(frame - round(LEAD * self.fps), 0)

    def now(self):
        return self.frame if self.target is None else self.target

    def skip(self, seconds):
        self.jump(min(max(self.now() + round(seconds * self.fps), 0), self.count - 1))

    def next_event(self):
        place = bisect_right(self.stops, self.now())
        if place < len(self.stops):
            self.jump(self.stops[place])

    def previous_event(self):
        # While playing, 1 second of leeway, so pressing it twice goes back two events
        place = bisect_left(self.stops, self.now() - (self.fps * self.speed if self.playing else 0)) - 1
        if place >= 0:
            self.jump(self.stops[place])

    def sign_start(self):
        """Goes to just before the sign in the picture first appeared."""
        if self.sign_shown is None:
            return
        place = self.sign_frames.index(self.sign_shown)
        # Frames less than 1 second apart count as the same sign
        while place > 0 and self.sign_frames[place] - self.sign_frames[place - 1] < self.fps:
            place -= 1
        self.jump(self.before(self.sign_frames[place]))

    def next_read(self, source):
        """Goes to the exact frame where a card's number next changes, or the change before if Shift is held."""
        now, last = self.now(), self.last_read.get(source, -math.inf)
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            if self.playing and 0 <= now - last <= self.fps * self.speed:  # so it doesn't go back to the same one
                now = last
            frame = max((read for read in self.reads[source] if read < now), default=None)
        else:
            frame = min((read for read in self.reads[source] if read > now), default=None)
        if frame is not None:
            self.last_read[source] = frame
            self.jump(frame)

    def honda_start(self):
        """Goes to just before Honda's latest reading."""
        place = bisect_right(self.honda_frames, self.now()) - 1
        if place >= 0:
            self.jump(self.before(self.honda_frames[place]))

    def read(self, frame):
        """Reads one frame. Jumping is slow, so only do it when the frame isn't next."""
        if frame != int(self.video.get(cv2.CAP_PROP_POS_FRAMES)):
            self.video.set(cv2.CAP_PROP_POS_FRAMES, frame)
        return self.video.read()[1]

    def tick(self):
        jumped = self.target is not None
        if self.target is not None:
            frame, self.target = self.target, None
            if not self.timeline.dragging:
                self.find_sign(frame)
        elif self.playing and not self.timeline.dragging:
            frame = max(min(self.frame + self.speed, self.count - 1), self.frame + 1)
            for skipped in range(self.frame + 1, frame):  # faster speeds draw fewer frames, but still check them for signs
                picture = self.read(skipped)
                if picture is not None and skipped in self.whole:
                    self.show_sign(skipped, picture)
        else:
            return
        picture = self.read(frame) if frame < self.count else None
        if picture is None:  # the end of the video
            self.set_playing(False)
            return
        self.show_frame(frame, picture, jumped)

    def show_frame(self, frame, picture, jumped=False):
        """Shows everything for one frame."""
        if frame in self.whole:
            self.show_sign(frame, picture)
        self.show_detected(frame)
        self.show_seen(frame)
        self.frame = frame
        self.timeline.set_frame(frame, jumped)
        self.image = to_image(picture)
        self.time.setText(f'<span style="font-weight: 600">{clock(frame / self.fps)}</span>'
                          f' / {clock(self.count / self.fps)}')
        self.timeline.update()
        self.update()

    def find_sign(self, frame):
        """After a jump, shows the last sign before this point."""
        place = bisect_right(self.sign_frames, frame) - 1
        if place < 0:
            self.sign_shown = self.sign.image = None
            self.sign.update()
        elif self.sign_frames[place] not in (frame, self.sign_shown):
            picture = self.read(self.sign_frames[place])
            if picture is not None:
                self.show_sign(self.sign_frames[place], picture)

    def show_sign(self, frame, picture):
        """Cuts a 4:5 area around the sign, kept inside the video."""
        _, x, y, w, h = self.whole[frame][0]
        height, width = picture.shape[:2]
        shape = Card.PICTURE_W / Card.PICTURE_H
        tall = min(max(h * height, w * width / shape) * 1.4, height, width / shape)
        crop_w, crop_h = round(tall * shape), round(tall)
        left = min(max(round(x * width - crop_w / 2), 0), width - crop_w)
        top = min(max(round(y * height - crop_h / 2), 0), height - crop_h)
        photo = cv2.cvtColor(picture[top:top + crop_h, left:left + crop_w], cv2.COLOR_BGR2GRAY)  # so it stands out from the video
        self.sign.image = to_image(cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR))
        # The same steps as the crops in 3_classifiers.ipynb
        crop = picture[round((y - h / 2) * height):round((y + h / 2) * height), round((x - w / 2) * width):round((x + w / 2) * width)]
        crop = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), CROP)
        self.sign.crop = to_image(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
        self.sign_shown = frame
        self.sign.update()

    def change_crop(self):
        """Switches the sign picture between the photo and the way the classifiers see it."""
        self.crop_button.on = not self.crop_button.on
        self.crop_button.switch.go(1.0 if self.crop_button.on else 0.0)
        self.crop_button.setToolTip(f"Switch to {'non-processed' if self.crop_button.on else 'processed'} view")
        self.sign.show_crop.go(1.0 if self.crop_button.on else 0.0)

    def change_reads(self):
        """Shows or hides everything the classifiers read: their cards, their colors on the timeline, and sign titles."""
        self.show_reads = not self.show_reads
        self.reads_button.on = self.show_reads
        self.reads_button.switch.go(1.0 if self.show_reads else 0.0)
        self.reads_button.setToolTip(f"{'Hide' if self.show_reads else 'Show'} classifier results (R)")
        self.timeline.reads.go(1.0 if self.show_reads else 0.0)
        for card in self.classifier_cards:
            card.setVisible(self.show_reads)
        self.show_seen(self.frame)
        self.place()
        self.update()

    def speed_at(self, source, frame):
        """The latest speed from Honda or a classifier at this point."""
        found = self.detected[source]
        place = bisect_right(found, frame, key=lambda mark: mark["frame"]) - 1
        return found[place]["speed"] if place >= 0 else None

    def show_detected(self, frame):
        """Shows what Honda and each classifier read at this point, or a dash if there's nothing."""
        for card, source in zip((self.honda_card, *self.classifier_cards), self.detected):
            text, time = self.lit[source].get(frame, ("—", ""))
            if source == "honda" and self.dash:
                text, time = self.dash_text(frame), ""
            card.value.change(text)
            card.time.change(time)

    def dash_at(self, frame):
        """What Honda's dash showed at a frame. 0 is blank."""
        frames, speeds = self.dash
        place = bisect_right(frames, frame) - 1
        return speeds[place] if place >= 0 else 0

    def dash_text(self, frame):
        """Honda's dash at a frame, crossed out if it doesn't match a real sign that's in view, or was just passed."""
        speed = self.dash_at(frame)
        if not speed:
            return "—"
        wait = HONDA_WAIT * self.fps
        signs = [m for m in self.timeline.marks if m["type"] == SIGN and "seen" in m and m["frame"] <= frame <= m["end"] + wait]
        return f"~{speed}" if signs and all(m["speed"] != speed for m in signs) else str(speed)

    def find_lit(self, counted):
        """Finds what each card shows at each frame: the last speed it read for a sign, crossed out if it's wrong, until
        just before the next sign. Also finds how long the first right reading took since YOLO first saw the sign. Honda
        has no time, since its reading was moved earlier."""
        self.lit = {source: {} for source in self.detected}
        for m in sorted(counted, key=lambda m: m["frame"]):
            begin = self.first_sight(m, counted)
            until = max(self.next_sign(m, counted) - round(CLEAR * self.fps), m["end"] + 1)
            for source, lit in self.lit.items():
                read, time, shown = None, None, None
                for frame in range(begin, m["end"] + 1):
                    read = self.read_at(source, m, begin, frame) or read
                    if read == m["speed"] and time is None:
                        time = "" if source == "honda" else f"{(frame - begin) / self.fps:.1f}s"
                    if read and frame >= m["frame"]:  # only shows once the label begins
                        shown = (str(read), time) if read == m["speed"] else (f"~{read}", "")
                        lit[frame] = shown
                if shown:
                    lit.update(dict.fromkeys(range(m["end"] + 1, until), shown))
        # Every frame where a new reading shows, right or wrong
        self.reads = {source: sorted(f for f in lit if lit.get(f - 1) != lit[f]) for source, lit in self.lit.items()}
        if self.dash:  # every change on Honda's dash
            self.reads["honda"] = self.dash[0][1:]

    def next_sign(self, mark, counted):
        """The frame where the next sign comes into view, labeled or not."""
        place = bisect_right(self.seen_frames, mark["end"] + SEEN_FOR * self.fps)
        starts = [max(m["frame"], mark["end"] + 1) for m in counted if m["end"] > mark["end"]]
        return min([*self.seen_frames[place:place + 1], *starts], default=self.count)

    def first_sight(self, mark, counted):
        """Where YOLO first saw a sign, without a 1/4 second gap. That can be before its label begins."""
        place, wait = bisect_left(self.seen_frames, mark["frame"]), SEEN_FOR * self.fps
        if place == len(self.seen_frames) or self.seen_frames[place] > mark["end"]:
            return mark["frame"]
        while place > 0 and self.seen_frames[place] - self.seen_frames[place - 1] <= wait and not any(
                m is not mark and m["frame"] <= self.seen_frames[place - 1] <= m["end"] + wait for m in counted):
            place -= 1
        return self.seen_frames[place]

    def read_at(self, source, sign, begin, frame):
        """The speed that won a classifier's last vote since YOLO first saw a sign, if any. Honda only counts if it's right,
        since its card already looks ahead."""
        if source == "honda":
            right = frame >= sign["frame"] and self.speed_at(source, frame) == sign["speed"]
            return sign["speed"] if right and not self.is_missed(sign, frame) else None
        frames, answers = self.guesses[source]
        last = bisect_right(frames, frame) - 1
        if last < 0 or frames[last] < begin:
            return None
        winner = vote(answers[bisect_left(frames, max(begin, frames[last] - VOTE * self.fps + 1)):last + 1])
        return int(winner) if winner and winner.isdigit() else None

    def answer(self, source, start, end):
        """What a classifier read for one sign. Every guess while the sign can be seen votes."""
        frames, answers = self.guesses[source]
        return vote(answers[bisect_left(frames, start):bisect_right(frames, end)])

    def real_at(self, frame):
        """The real signs whose span includes a frame."""
        return [m for m in self.timeline.marks if m["type"] == SIGN and m["frame"] <= frame <= m["end"]]

    def is_real(self, place):
        """True if this sighting is in a real sign's span, or up to 1/4 second after it."""
        return bool(self.real_from(place))

    def real_from(self, place):
        """The real signs this sighting is in the span of, or up to 1/4 second after."""
        frame = self.seen_frames[place]
        return self.real_at(frame) or [m for m in self.timeline.marks if m["type"] == SIGN and 0 < frame - m["end"] <= SEEN_FOR * self.fps]

    def show_seen(self, frame):
        """Shows the boxes while a sign is being seen, and for 1/4 second after: green in a real sign's span, and blue
        outside."""
        place = bisect_right(self.seen_frames, frame) - 1
        wait = SEEN_FOR * self.fps * (self.speed if self.playing else 1)  # 1/4 second in real time, at any speed
        seen = place >= 0 and frame - self.seen_frames[place] <= wait
        # A box stays in its last position only if the same sign is found again soon, so it doesn't stay behind
        # after the sign has passed
        had, self.boxes = bool(self.boxes), []
        if seen:
            last = self.seen_frames[place]
            after = self.seen_frames[place + 1] if place + 1 < len(self.seen_frames) else None
            back = [] if after is None or after - last > wait else self.signs[after]
            for box in self.signs[last]:
                if frame - last < (self.speed if self.playing else 1) or any(near(box, b, after - last) for b in back):
                    self.boxes.append(box)
        # Based on when it was last seen, so it doesn't turn blue when the span ends before the 1/4 second does
        self.box_color = MARK_COLORS[SIGN] if seen and self.is_real(place) else BLUE
        if self.boxes:  # a new box starts with its color
            self.box_fade.go(self.box_color) if had else self.box_fade.jump(self.box_color)
        self.show_status(frame, place, seen)

    def show_status(self, frame, place, seen):
        """Says what's happening under the sign picture, and how long the sign has been seen."""
        marks = [] if self.sign_shown is None else self.real_from(bisect_left(self.seen_frames, self.sign_shown))
        lost = [] if seen else [m for m in self.real_at(frame) if "seen" in m and self.is_lost(m, place)]
        if lost:
            marks, title = lost, "Not detected"
        elif self.sign_shown is None:
            title = "No sign yet"
        elif not marks and seen:
            title = "Unlabeled"
        elif any("seen" in m and m["frame"] <= frame <= m["end"] for m in marks) or marks and seen and self.box_color != BLUE:
            speeds = {m["speed"] for m in marks}
            title = f"Labeled {speeds.pop()}" if len(speeds) == 1 else "Labeled sign"  # if two have different speeds
        else:  # its label, or what the neural network read if it isn't labeled
            read = self.show_reads and self.answer("neural_network", self.seen_frames[self.first_seen()], self.sign_shown)
            speeds = {m["speed"] for m in marks} if marks else {read} if read and read.isdigit() else set()
            title = f"Previous {speeds.pop()}" if len(speeds) == 1 else "Previous sign"
        time = "—" if title == "No sign yet" else f"{self.seen_count(marks, place) / self.fps:.0f}s"
        new = False
        if title.startswith(("Labeled", "Unlabeled")):  # the text is only animated for a new sign
            found = [m["frame"] for m in marks] or self.seen_frames[self.first_seen()]
            same = found == self.found or bool(marks) and isinstance(self.found, int) and self.carries_on(self.found)
            new, self.found = not same, found
        if title != self.sign.title.text:
            self.sign.title.change(title, new)
            self.sign.value.change(time, new)
        elif time != self.sign.value.text:  # only counting up, so it doesn't fade every second
            self.sign.value.text = time
            self.sign.update()

    def seen_count(self, marks, place):
        """How many frames a sign has been seen in so far. Only counts the frames where YOLO found it."""
        if marks:  # everything in its span
            end = min(place, bisect_right(self.seen_frames, max(m["end"] for m in marks)) - 1)
            return max(end + 1 - bisect_left(self.seen_frames, min(m["frame"] for m in marks)), 0)
        if self.sign_shown is None:
            return 0
        return bisect_left(self.seen_frames, self.sign_shown) + 1 - self.first_seen()

    def carries_on(self, start):
        """True if the sign in the picture has been seen since a frame, without a 1/4 second gap. Its label can begin later."""
        place = bisect_left(self.seen_frames, self.sign_shown)
        while place > 0 and self.seen_frames[place] > start and self.seen_frames[place] - self.seen_frames[place - 1] <= SEEN_FOR * self.fps:
            place -= 1
        return self.seen_frames[place] == start

    def first_seen(self):
        """Where an unlabeled sign in the picture was first seen. It starts after a labeled sign, or a gap of over 1/4 second."""
        first = bisect_left(self.seen_frames, self.sign_shown)
        while first > 0 and self.seen_frames[first] - self.seen_frames[first - 1] <= SEEN_FOR * self.fps and not self.is_real(first - 1):
            first -= 1
        return first

    def is_lost(self, mark, place):
        """True if this part of a real sign's span, between two sightings, is long enough to count as not detected."""
        start = max(mark["frame"], self.seen_frames[place] + SEEN_FOR * self.fps if place >= 0 else 0)
        end = min(mark["end"], self.seen_frames[place + 1] if place + 1 < len(self.seen_frames) else mark["end"])
        return end - start >= LOST_FOR * self.fps

    def is_missed(self, mark, frame):
        """True in the part of a real sign's span where it says not detected."""
        place = bisect_right(self.seen_frames, frame) - 1
        seen = place >= 0 and frame - self.seen_frames[place] <= SEEN_FOR * self.fps
        return not seen and self.is_lost(mark, place)

    def place(self):
        tall, height = self.tall(), self.bar.sizeHint().height()
        gap, top = Card.GAP, self.height() - height
        x, y = EDGE, EDGE + Title.TOP
        self.sign_caption.move(x, y)
        self.sign.move(x, y + Title.SPACE)
        if tall:  # the small cards beside the sign picture
            x += self.sign.width() + gap
        else:  # the small cards under the sign picture
            y += Title.SPACE + self.sign.height() + gap
        self.caption.move(x, y)
        y += Title.SPACE
        for card in [card for card in self.small_cards if not card.isHidden()]:
            card.move(x, y)
            y += card.height()
        self.cards.resize(x + self.sign.width() + EDGE, max(y, self.sign.y() + self.sign.height()))
        if tall:  # the cards right under the video, and the bar stays at the bottom
            self.sidebar.setGeometry(0, round(self.video_area().bottom()), self.width(), EDGE + self.tallest())
        else:  # the bar is right under the video or the sidebar, whichever ends lower
            bottom = round(self.video_area().bottom())
            top = min(top, max(bottom, self.cards.height()))
            self.sidebar.setGeometry(self.width() - self.cards.width(), 0, self.cards.width(), top)
        self.bar.setGeometry(0, top, self.width(), height)

    def resizeEvent(self, event):
        self.place()

    def fit(self, width, height):
        """The biggest size the video can be in a space."""
        return self.video_size.scaled(max(width, 1), max(height, 1), Qt.AspectRatioMode.KeepAspectRatio)

    def tallest(self):
        """The height of the taller of the two sections."""
        return Title.TOP + Title.SPACE + max(self.sign.height(), sum(card.height() for card in self.small_cards))

    def sizes(self):
        """How big the video can be beside the sidebar, and above the cards, with a gap around it."""
        height = self.height() - self.bar.sizeHint().height() - EDGE
        return (self.fit(self.width() - self.sign.width() - 3 * EDGE, height),
                self.fit(self.width() - 2 * EDGE, height - self.tallest() - EDGE))

    def tall(self):
        """True if the video is bigger with the cards under it than with a sidebar."""
        beside, above = self.sizes()
        return above.width() > beside.width()

    def video_area(self):
        beside, above = self.sizes()
        if self.tall():  # at the top, with the cards right under it
            return QRectF((self.width() - above.width()) / 2, EDGE, above.width(), above.height())
        space = self.width() - self.sign.width() - 2 * EDGE  # left of the sidebar
        return QRectF((space + EDGE - beside.width()) // 2, EDGE, beside.width(), beside.height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.white)
        if self.image is None:
            return
        area = self.video_area()
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.WindingFill)  # keeps the parts that overlap
        radius = Card.RADIUS
        path.addRoundedRect(area, radius, radius)
        path.addRect(QRectF(area.right() - radius, area.top(), radius, radius))  # a square top right corner, on purpose
        path.addRect(QRectF(area.left(), area.bottom() - radius, radius, radius))  # and a square bottom left corner
        painter.setClipPath(path)
        painter.drawImage(area, self.image)
        painter.setClipping(False)
        line = max(round((area.width() + area.height()) / 2 * BOX_SCALE), 2)  # YOLO's rule: a bigger video gets a thicker line
        painter.setPen(QPen(self.box_fade.now, line))
        out = line / 2  # draws the line just outside the sign, so it does not cover it
        for _, x, y, w, h in self.boxes:
            box = QRectF(area.x() + (x - w / 2) * area.width(), area.y() + (y - h / 2) * area.height(),
                         w * area.width(), h * area.height()).adjusted(-out, -out, out, out)
            radius = min(line * 2, box.width() / 4)  # less rounding on tiny signs
            painter.drawRoundedRect(box, radius, radius)


class App(QStackedWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)
        for file in (ROOT / "tools" / "fonts").glob("*.ttf"):
            QFontDatabase.addApplicationFont(str(file))
        self.setStyleSheet(STYLE)
        self.resize(1508, 855)  # fits the sidebar, video and bar with no empty space
        self.setMinimumSize(786, 574)  # so the cards always fit
        self.viewer: Viewer | None = None
        self.addWidget(self.start_page())
        self.addWidget(self.error_page())
        self.loading, self.modal = Loading(self), Modal(self)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.loading.setGeometry(self.rect())
        self.modal.setGeometry(self.rect())

    def start_page(self):
        self.drive_box, self.version_box = QComboBox(), QComboBox()
        self.drive_box.addItems(drive_names())
        self.version_box.addItems(version_names())
        self.version_box.setCurrentIndex(self.version_box.count() - 1)  # the newest
        self.go_button = HoverButton("Go", QColor("white"), PILL)
        self.go_button.setEnabled(bool(drive_names() and version_names()))
        self.go_button.clicked.connect(self.go)
        grid = QGridLayout()
        for row, (name, box) in enumerate([("Drive", self.drive_box), ("Version", self.version_box)]):
            box.setMinimumWidth(280)
            grid.addWidget(QLabel(name), row, 0)
            grid.addWidget(box, row, 1)
        grid.addWidget(self.go_button, 2, 1)
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.addStretch()
        middle = QHBoxLayout()
        middle.addStretch()
        middle.addLayout(grid)
        middle.addStretch()
        outer.addLayout(middle)
        outer.addStretch()
        return page

    def error_page(self):
        self.message, self.back = QLabel(), HoverButton("Back", QColor("white"), PILL)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.back.clicked.connect(lambda: self.setCurrentIndex(0))
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.addStretch()
        for widget in (self.message, self.back):
            outer.addWidget(widget, alignment=Qt.AlignmentFlag.AlignHCenter)
            outer.addSpacing(8)
        outer.addStretch()
        return page

    def go(self):
        self.drive, self.version = self.drive_box.currentText(), self.version_box.currentText()
        self.results = results_file(self.drive, self.version)
        if not self.results.exists():
            return self.show_error("Run 2_yolo.ipynb first.")
        self.open_viewer()

    def show_error(self, text):
        self.message.setText(text)
        self.setCurrentIndex(1)
        self.loading.stop()

    def open_viewer(self):
        self.viewer = Viewer(self.drive, self.version, self.loading, self.modal)
        self.viewer.closed.connect(self.close_viewer)
        self.setWindowTitle(self.viewer.windowTitle())
        self.viewer.windowTitleChanged.connect(self.setWindowTitle)  # when the version changes
        self.addWidget(self.viewer)
        self.setCurrentWidget(self.viewer)
        self.loading.stop()

    def close_viewer(self):
        """Goes back to the menu."""
        self.viewer.timer.stop()
        self.viewer.video.release()
        self.removeWidget(self.viewer)
        self.viewer.deleteLater()
        self.viewer = None
        self.setWindowTitle(TITLE)
        self.setCurrentIndex(0)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = App()
    if len(sys.argv) == 3:
        if sys.argv[1] in drive_names() and sys.argv[2] in version_names():
            window.drive_box.setCurrentText(sys.argv[1])
            window.version_box.setCurrentText(sys.argv[2])
            window.go_button.click()
    window.show()
    sys.exit(app.exec())
