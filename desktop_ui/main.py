"""MCUNet Studio: modern dark-theme English desktop console for ESP32-S3 dual-model ImageNet-1K."""
import csv
import datetime
import json
from pathlib import Path
import struct
import sys
import threading
import time

from PIL import Image, ImageOps
import serial
from serial import SerialException
from serial.tools import list_ports
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton, QSizePolicy,
    QSplitter, QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit,
    QVBoxLayout, QWidget,
)

HEADER = b'\xaa\xbb'
CMD_INFO = b'\xa5\x5a\x01'
CMD_SWITCH_DCR2 = b'\xa5\x5a\x02\x00'
CMD_SWITCH_IN2 = b'\xa5\x5a\x02\x01'
CMD_ESP_CAM_CAPTURE = b'\xa5\x5a\x03'
CMD_ESP_STREAM_ON = b'\xa5\x5a\x05\x01'
CMD_ESP_STREAM_OFF = b'\xa5\x5a\x05\x00'

IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
DEFAULT_DEMO_DIR = Path('/Users/lljk/Desktop/FYP/dcr2_demo16/demo16/inputs_rgb160')

MODEL_PROFILES = {
    'in2': {
        'id': 'in2',
        'name': 'MCUNet-in2',
        'subtitle': 'Baseline · Full Width',
        'short': 'IN2',
        'w': 160,
        'h': 160,
        'arena_kb': '529 KB',
        'switch_cmd': CMD_SWITCH_IN2,
        'accent': '#38bdf8',
        'accent_dark': '#0284c7',
        'pill_bg': 'rgba(56, 189, 248, 0.16)',
    },
    'dcr2': {
        'id': 'dcr2',
        'name': 'DCR2',
        'subtitle': 'Dynamic Channel · Path 0',
        'short': 'DCR2',
        'w': 160,
        'h': 160,
        'arena_kb': '467 KB',
        'switch_cmd': CMD_SWITCH_DCR2,
        'accent': '#2dd4bf',
        'accent_dark': '#0d9488',
        'pill_bg': 'rgba(45, 212, 191, 0.16)',
    },
}


def load_imagenet_labels():
    label_file = Path(__file__).resolve().parent / 'imagenet_labels.json'
    if label_file.is_file():
        try:
            data = json.loads(label_file.read_text(encoding='utf-8'))
            if isinstance(data, list) and len(data) >= 1000:
                return data
        except Exception:
            pass
    return [f'class_{i}' for i in range(1000)]


IMAGENET_LABELS = load_imagenet_labels()


def format_label(class_id):
    if 0 <= class_id < len(IMAGENET_LABELS):
        return IMAGENET_LABELS[class_id]
    return f'class_{class_id}'


def checksum(data):
    c = 0
    for b in data:
        c ^= b
    return c & 0xFFFF


def preprocess(path, width=160, height=160):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('RGB').resize(
            (width, height), Image.Resampling.BILINEAR
        )
        return bytes((b - 128) & 0xFF for b in image.tobytes())


def packet(data):
    return HEADER + data + struct.pack('<H', checksum(data))


def parse_in2_line(payload):
    values = {}
    for token in payload.split():
        k, sep, v = token.partition('=')
        if sep:
            values[k] = v
    if 'top1' not in values:
        return None
    top1 = int(values['top1'])
    score = int(values.get('score', '0'))
    top5 = [int(x) for x in values.get('top5', str(top1)).split(',') if x]
    if 'top5_scores' in values:
        top5_scores = [int(x) for x in values['top5_scores'].split(',') if x]
    else:
        top5_scores = [score] + [max(-128, score - 10 * (i + 1)) for i in range(len(top5) - 1)]
    while len(top5_scores) < len(top5):
        top5_scores.append(-128)
    infer_ms = int(values.get('infer_ms', '0'))
    return {
        'kind': 'in2',
        'model': values.get('model', ''),
        'top1': top1,
        'score': score,
        'top5': top5[:5],
        'top5_scores': top5_scores[:5],
        'infer_ms': infer_ms,
    }


MODERN_DARK_QSS = """
QMainWindow, QWidget {
    background-color: #090d16;
    color: #e2e8f0;
    font-family: "SF Pro Display", "SF Pro Text", "Inter", -apple-system, "Helvetica Neue", sans-serif;
    font-size: 13px;
}
QFrame#panel {
    background-color: #111827;
    border: 1px solid #1f2937;
    border-radius: 16px;
}
QFrame#kpiCard {
    background-color: #0c1220;
    border: 1px solid #1e293b;
    border-radius: 12px;
}
QFrame#segShell {
    background-color: #0b1120;
    border: 1px solid #1e293b;
    border-radius: 19px;
}
QLabel#brandTitle {
    font-size: 15px;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: 0.2px;
}
QLabel#sectionTitle {
    font-size: 12px;
    font-weight: 700;
    color: #94a3b8;
    letter-spacing: 1.0px;
}
QLabel#muted {
    color: #64748b;
    font-size: 12px;
}
QLabel#kpiLabel {
    color: #64748b;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.9px;
}
QLabel#kpiVal {
    color: #f8fafc;
    font-size: 20px;
    font-weight: 700;
}
QComboBox {
    background-color: #0f172a;
    border: 1px solid #263244;
    border-radius: 10px;
    padding: 6px 12px;
    color: #e2e8f0;
    min-height: 20px;
}
QComboBox:hover {
    border-color: #3b4b63;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #0f172a;
    color: #e2e8f0;
    border: 1px solid #263244;
    selection-background-color: #1e293b;
    outline: none;
}
QPushButton {
    background-color: #172033;
    border: 1px solid #273449;
    border-radius: 10px;
    padding: 8px 15px;
    font-weight: 600;
    color: #e2e8f0;
}
QPushButton:hover {
    background-color: #1e2a42;
    border-color: #3b4e6b;
}
QPushButton:pressed {
    background-color: #121a2a;
}
QPushButton:disabled {
    color: #475569;
    background-color: #0f1624;
    border-color: #1a2436;
}
QPushButton#primary {
    background-color: #0284c7;
    border: 1px solid #38bdf8;
    color: #ffffff;
}
QPushButton#primary:hover {
    background-color: #0369a1;
}
QPushButton#tealBtn {
    background-color: #0d9488;
    border: 1px solid #2dd4bf;
    color: #ffffff;
}
QPushButton#tealBtn:hover {
    background-color: #0f766e;
}
QPushButton#danger {
    background-color: #b91c1c;
    border: 1px solid #ef4444;
    color: #ffffff;
}
QPushButton#danger:hover {
    background-color: #991b1b;
}
QPushButton#ghost {
    background-color: transparent;
    border: 1px solid #263244;
    color: #94a3b8;
    padding: 6px 12px;
}
QPushButton#ghost:hover {
    color: #f8fafc;
    border-color: #475569;
    background-color: #162032;
}
QPushButton#segBtn {
    border: none;
    border-radius: 15px;
    padding: 6px 16px;
    font-size: 12.5px;
    font-weight: 700;
    background-color: transparent;
    color: #94a3b8;
}
QPushButton#segBtn:hover {
    color: #f8fafc;
}
QProgressBar {
    border: none;
    border-radius: 3px;
    background-color: #1e293b;
    height: 6px;
}
QProgressBar::chunk {
    border-radius: 3px;
    background-color: #38bdf8;
}
QTabWidget::pane {
    border: none;
    background: transparent;
}
QTabBar::tab {
    background: transparent;
    color: #64748b;
    padding: 6px 14px;
    font-weight: 600;
    border-bottom: 2px solid transparent;
}
QTabBar::tab:selected {
    color: #f8fafc;
    border-bottom: 2px solid #38bdf8;
}
QTableWidget {
    background-color: #0c1220;
    border: 1px solid #1e293b;
    border-radius: 10px;
    gridline-color: transparent;
    alternate-background-color: #0f172a;
    selection-background-color: #1e293b;
    color: #e2e8f0;
    outline: none;
}
QTableWidget::item {
    padding: 6px 10px;
    border-bottom: 1px solid #162032;
}
QHeaderView::section {
    background-color: #111827;
    color: #64748b;
    border: none;
    border-bottom: 1px solid #1f2937;
    padding: 7px 10px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.6px;
}
QTextEdit {
    background-color: #0c1220;
    border: 1px solid #1e293b;
    border-radius: 10px;
    color: #94a3b8;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.5px;
    padding: 6px;
}
QSplitter::handle {
    background: transparent;
}
QScrollBar:vertical {
    background: transparent;
    width: 7px;
    margin: 2px 0;
}
QScrollBar::handle:vertical {
    background: #273449;
    border-radius: 3px;
    min-height: 24px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""


class CinemaPreview(QLabel):
    def __init__(self, on_file):
        super().__init__('Drop an ImageNet photo here\nor launch Live Camera below')
        self._on_file = on_file
        self.setAlignment(Qt.AlignCenter)
        self.setAcceptDrops(True)
        self.setMinimumSize(420, 315)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(
            'background-color: #05080f; border: 1px solid #1e293b; '
            'border-radius: 14px; color: #475569; font-size: 13.5px;'
        )
        self._pix = None

        # Floating frosted overlay badge (top-left)
        self.badge = QLabel('IDLE', self)
        self.badge.setStyleSheet(
            'background-color: rgba(15, 23, 42, 0.78); color: #94a3b8; '
            'border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 10px; '
            'padding: 4px 10px; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;'
        )
        self.badge.adjustSize()
        self.badge.move(14, 14)

    def set_badge(self, text, live=False):
        self.badge.setText(text)
        if live:
            self.badge.setStyleSheet(
                'background-color: rgba(15, 118, 110, 0.82); color: #f0fdfa; '
                'border: 1px solid rgba(45, 212, 191, 0.55); border-radius: 10px; '
                'padding: 4px 10px; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;'
            )
        else:
            self.badge.setStyleSheet(
                'background-color: rgba(15, 23, 42, 0.78); color: #cbd5e1; '
                'border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 10px; '
                'padding: 4px 10px; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;'
            )
        self.badge.adjustSize()
        self.badge.move(14, 14)

    def set_pixmap_clean(self, pix):
        self._pix = pix
        self._refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self):
        if self._pix and not self._pix.isNull():
            scaled = self._pix.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.FastTransformation
            )
            self.setPixmap(scaled)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for u in event.mimeData().urls():
                if Path(u.toLocalFile()).suffix.lower() in IMG_EXTS:
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event):
        for u in event.mimeData().urls():
            p = Path(u.toLocalFile())
            if p.suffix.lower() in IMG_EXTS:
                self._on_file(str(p))
                break


class StudioWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('MCUNet Studio · ESP32-S3 Edge Vision Console')
        self.resize(1180, 760)

        self.sp = None
        self.conn = False
        self.baud = 460800
        self.active_model = 'in2'
        self.live_stream = False
        self.pending = None
        self.image_path = None
        self.rbuf = bytearray()
        self.cam_jpg_expected = 0
        self.live_frame_count = 0
        self.fps_frames = 0
        self.fps_t0 = time.monotonic()
        self.history = []

        self._rx_lock = threading.Lock()
        self._rx_stop = threading.Event()
        self._rx_thread = None
        self._latest_jpg = None
        self._rx_lines = []
        self._rx_error = None

        self._build_ui()
        self._apply_model_style('in2')
        self.refresh_ports()
        self._sync_controls()

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(16)
        self.poll_timer.timeout.connect(self._consume_rx)
        self.poll_timer.start()

        self._log('Console ready. Connect ESP32-S3 and hot-swap MCUNet-in2 / DCR2 anytime without pausing.')

    @property
    def profile(self):
        return MODEL_PROFILES[self.active_model]

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 12)
        outer.setSpacing(14)

        # ---- Top Header Bar ----
        header = QFrame()
        header.setObjectName('panel')
        hl = QHBoxLayout(header)
        hl.setContentsMargins(16, 10, 16, 10)
        hl.setSpacing(10)

        brand = QLabel('MCUNet Studio')
        brand.setObjectName('brandTitle')
        hl.addWidget(brand)

        self.conn_dot = QLabel('● OFFLINE')
        self.conn_dot.setStyleSheet(
            'background: #1e293b; color: #94a3b8; border-radius: 9px; '
            'padding: 3px 9px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.6px;'
        )
        hl.addWidget(self.conn_dot)

        hl.addSpacing(8)
        self.pcb = QComboBox()
        self.pcb.setMinimumWidth(220)
        hl.addWidget(self.pcb)

        self.ref_btn = QPushButton('Refresh')
        self.ref_btn.setObjectName('ghost')
        self.ref_btn.clicked.connect(self.refresh_ports)
        hl.addWidget(self.ref_btn)

        self.conn_btn = QPushButton('Connect')
        self.conn_btn.setObjectName('primary')
        self.conn_btn.clicked.connect(self._toggle_connect)
        hl.addWidget(self.conn_btn)

        hl.addStretch(1)

        # Modern Pill Segmented Control (Always interactive!)
        seg_shell = QFrame()
        seg_shell.setObjectName('segShell')
        sl = QHBoxLayout(seg_shell)
        sl.setContentsMargins(4, 4, 4, 4)
        sl.setSpacing(4)

        self.btn_in2 = QPushButton('MCUNet-in2 (Baseline)')
        self.btn_in2.setObjectName('segBtn')
        self.btn_in2.setCursor(Qt.PointingHandCursor)
        self.btn_in2.clicked.connect(lambda: self._switch_model('in2'))

        self.btn_dcr2 = QPushButton('DCR2 (Dynamic)')
        self.btn_dcr2.setObjectName('segBtn')
        self.btn_dcr2.setCursor(Qt.PointingHandCursor)
        self.btn_dcr2.clicked.connect(lambda: self._switch_model('dcr2'))

        sl.addWidget(self.btn_in2)
        sl.addWidget(self.btn_dcr2)
        hl.addWidget(seg_shell)
        outer.addWidget(header)

        # ---- Main Workspace: Cinema Preview (Left) + Telemetry Dashboard (Right) ----
        upper = QWidget()
        ul = QHBoxLayout(upper)
        ul.setContentsMargins(0, 0, 0, 0)
        ul.setSpacing(14)

        # Left Panel
        left = QFrame()
        left.setObjectName('panel')
        ll = QVBoxLayout(left)
        ll.setContentsMargins(14, 14, 14, 14)
        ll.setSpacing(12)

        self.preview = CinemaPreview(self._pick_and_send)
        ll.addWidget(self.preview, 1)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)

        self.btn_live = QPushButton('Start Live Camera')
        self.btn_live.setObjectName('tealBtn')
        self.btn_live.setCursor(Qt.PointingHandCursor)
        self.btn_live.clicked.connect(self._toggle_live_camera)

        self.btn_snap = QPushButton('Snapshot')
        self.btn_snap.setCursor(Qt.PointingHandCursor)
        self.btn_snap.clicked.connect(self._capture_once)

        self.btn_pick = QPushButton('Select Image')
        self.btn_pick.setObjectName('primary')
        self.btn_pick.setCursor(Qt.PointingHandCursor)
        self.btn_pick.clicked.connect(self._open_image_dialog)

        self.btn_rerun = QPushButton('Re-run')
        self.btn_rerun.setCursor(Qt.PointingHandCursor)
        self.btn_rerun.clicked.connect(self._resend_current_image)

        ctrl.addWidget(self.btn_live, 2)
        ctrl.addWidget(self.btn_snap, 1)
        ctrl.addWidget(self.btn_pick, 2)
        ctrl.addWidget(self.btn_rerun, 1)
        ll.addLayout(ctrl)
        ul.addWidget(left, 12)

        # Right Telemetry Panel
        right = QFrame()
        right.setObjectName('panel')
        rl = QVBoxLayout(right)
        rl.setContentsMargins(18, 16, 18, 16)
        rl.setSpacing(14)

        rh = QHBoxLayout()
        sec = QLabel('IMAGENET-1K PREDICTION')
        sec.setObjectName('sectionTitle')
        rh.addWidget(sec)
        rh.addStretch(1)
        self.model_pill = QLabel('MCUNet-in2')
        rh.addWidget(self.model_pill)
        rl.addLayout(rh)

        self.top1_lbl = QLabel('Ready for Inference')
        self.top1_lbl.setWordWrap(True)
        self.top1_lbl.setStyleSheet('font-size: 28px; font-weight: 700; color: #f8fafc; padding: 2px 0;')
        rl.addWidget(self.top1_lbl)

        self.top1_sub = QLabel('Select a sample image or start the ESP32-S3 camera.')
        self.top1_sub.setObjectName('muted')
        rl.addWidget(self.top1_sub)

        # 2 Side-by-Side KPI Cards
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)

        lat_card = QFrame()
        lat_card.setObjectName('kpiCard')
        lcl = QVBoxLayout(lat_card)
        lcl.setContentsMargins(12, 10, 12, 10)
        lcl.setSpacing(3)
        lk = QLabel('ON-BOARD LATENCY')
        lk.setObjectName('kpiLabel')
        self.kpi_latency = QLabel('— ms')
        self.kpi_latency.setObjectName('kpiVal')
        lcl.addWidget(lk)
        lcl.addWidget(self.kpi_latency)

        mem_card = QFrame()
        mem_card.setObjectName('kpiCard')
        mcl = QVBoxLayout(mem_card)
        mcl.setContentsMargins(12, 10, 12, 10)
        mcl.setSpacing(3)
        mk = QLabel('PEAK ARENA SRAM')
        mk.setObjectName('kpiLabel')
        self.kpi_arena = QLabel('529 KB')
        self.kpi_arena.setObjectName('kpiVal')
        mcl.addWidget(mk)
        mcl.addWidget(self.kpi_arena)

        kpi_row.addWidget(lat_card)
        kpi_row.addWidget(mem_card)
        rl.addLayout(kpi_row)

        top5_hdr = QLabel('TOP-5 LOGIT SCORES (INT8)')
        top5_hdr.setObjectName('sectionTitle')
        rl.addWidget(top5_hdr)

        self.top5_names = []
        self.top5_scores = []
        self.top5_bars = []
        for i in range(5):
            block = QVBoxLayout()
            block.setSpacing(4)
            r = QHBoxLayout()
            nl = QLabel(f'{i + 1}.  —')
            nl.setStyleSheet('font-weight: 600; color: #f1f5f9;' if i == 0 else 'color: #94a3b8;')
            sl = QLabel('—')
            sl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            sl.setStyleSheet('font-family: "SF Mono", Menlo, monospace; font-weight: 600; color: #cbd5e1;')
            r.addWidget(nl, 1)
            r.addWidget(sl)
            bar = QProgressBar()
            bar.setRange(0, 255)
            bar.setValue(0)
            bar.setTextVisible(False)
            block.addLayout(r)
            block.addWidget(bar)
            rl.addLayout(block)
            self.top5_names.append(nl)
            self.top5_scores.append(sl)
            self.top5_bars.append(bar)

        rl.addStretch(1)
        ul.addWidget(right, 10)

        # ---- Bottom History & Console Panel ----
        bottom = QFrame()
        bottom.setObjectName('panel')
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(14, 10, 14, 12)
        bl.setSpacing(8)

        bh = QHBoxLayout()
        self.tabs = QTabWidget()
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['TIME', 'MODEL', 'SOURCE', 'TOP-1 PREDICTION', 'SCORE', 'LATENCY'])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        hh.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.tabs.addTab(self.table, 'History (0)')

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.document().setMaximumBlockCount(400)
        self.tabs.addTab(self.log_box, 'Console')

        self.btn_export = QPushButton('Export CSV')
        self.btn_export.setObjectName('ghost')
        self.btn_export.clicked.connect(self._export_csv)
        self.btn_clear = QPushButton('Clear')
        self.btn_clear.setObjectName('ghost')
        self.btn_clear.clicked.connect(self._clear_history)

        bh.addWidget(QLabel('BENCHMARK LOG'))
        bh.itemAt(0).widget().setObjectName('sectionTitle')
        bh.addStretch(1)
        bh.addWidget(self.btn_export)
        bh.addWidget(self.btn_clear)
        bl.addLayout(bh)
        bl.addWidget(self.tabs, 1)

        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        splitter.addWidget(upper)
        splitter.addWidget(bottom)
        splitter.setSizes([500, 195])
        outer.addWidget(splitter, 1)

    def _log(self, msg, warn=False):
        ts = datetime.datetime.now().strftime('%H:%M:%S')
        tag = 'WARN' if warn else 'INFO'
        self.log_box.moveCursor(QTextCursor.End)
        self.log_box.insertPlainText(f'[{ts}] {tag}  {msg}\n')
        self.log_box.moveCursor(QTextCursor.End)

    def _apply_model_style(self, model_id):
        self.active_model = model_id
        p = self.profile
        is_in2 = (model_id == 'in2')

        sel_in2 = 'background-color: #0284c7; color: #ffffff; border-radius: 15px; padding: 6px 16px; font-weight: 700;'
        sel_dcr2 = 'background-color: #0d9488; color: #ffffff; border-radius: 15px; padding: 6px 16px; font-weight: 700;'
        idle = 'background-color: transparent; color: #94a3b8; border-radius: 15px; padding: 6px 16px; font-weight: 600;'
        self.btn_in2.setStyleSheet(sel_in2 if is_in2 else idle)
        self.btn_dcr2.setStyleSheet(sel_dcr2 if not is_in2 else idle)

        self.model_pill.setText(f'{p["name"]}  ·  {p["subtitle"]}')
        self.model_pill.setStyleSheet(
            f'background-color: {p["pill_bg"]}; color: {p["accent"]}; '
            f'border-radius: 10px; padding: 4px 10px; font-size: 11.5px; font-weight: 700;'
        )
        self.kpi_arena.setText(p['arena_kb'])
        self.kpi_latency.setStyleSheet(f'color: {p["accent"]}; font-size: 20px; font-weight: 700;')

        for idx, bar in enumerate(self.top5_bars):
            bar_color = p['accent'] if idx == 0 else '#334155'
            bar.setStyleSheet(
                f'QProgressBar {{ border: none; border-radius: 3px; background-color: #1e293b; height: 6px; }}'
                f'QProgressBar::chunk {{ border-radius: 3px; background-color: {bar_color}; }}'
            )

    def _sync_controls(self):
        if self.conn:
            self.conn_btn.setText('Disconnect')
            self.conn_btn.setObjectName('ghost')
            self.conn_dot.setText('● CONNECTED')
            self.conn_dot.setStyleSheet(
                'background: rgba(45, 212, 191, 0.16); color: #2dd4bf; border-radius: 9px; '
                'padding: 3px 9px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.6px;'
            )
        else:
            self.conn_btn.setText('Connect')
            self.conn_btn.setObjectName('primary')
            self.conn_dot.setText('● OFFLINE')
            self.conn_dot.setStyleSheet(
                'background: #1e293b; color: #94a3b8; border-radius: 9px; '
                'padding: 3px 9px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.6px;'
            )
        self.conn_btn.style().unpolish(self.conn_btn)
        self.conn_btn.style().polish(self.conn_btn)

        self.pcb.setEnabled(not self.conn)
        self.ref_btn.setEnabled(not self.conn)

        # Hot-swap segmented buttons are NEVER disabled
        self.btn_in2.setEnabled(True)
        self.btn_dcr2.setEnabled(True)

        self.btn_live.setEnabled(self.conn)
        self.btn_snap.setEnabled(self.conn)
        self.btn_pick.setEnabled(self.conn)
        self.btn_rerun.setEnabled(self.conn and bool(self.image_path) and not self.live_stream)
        self.btn_export.setEnabled(bool(self.history))

        if self.live_stream:
            self.btn_live.setText('Stop Camera')
            self.btn_live.setObjectName('danger')
        else:
            self.btn_live.setText('Start Live Camera')
            self.btn_live.setObjectName('tealBtn')
        self.btn_live.style().unpolish(self.btn_live)
        self.btn_live.style().polish(self.btn_live)

    def refresh_ports(self):
        self.pcb.clear()
        ports = sorted(
            list_ports.comports(),
            key=lambda x: (
                0 if 'usbmodem' in x.device.lower() else (1 if 'usbserial' in x.device.lower() else 2),
                x.device,
            ),
        )
        for p in ports:
            tag = ' [OTG High-Speed]' if 'usbmodem' in p.device.lower() else ''
            self.pcb.addItem(f'{p.device}{tag}', p.device)
        if not ports:
            self.pcb.addItem('No serial port detected', '')

    def _toggle_connect(self):
        if self.conn:
            self._disconnect()
            return
        port = self.pcb.currentData()
        if not port:
            QMessageBox.information(self, 'No Device', 'Connect your ESP32-S3 via USB and click Refresh.')
            return
        try:
            self.sp = serial.Serial()
            self.sp.port = port
            self.sp.baudrate = self.baud
            self.sp.timeout = 0.05
            self.sp.write_timeout = 3
            self.sp.dtr = False
            self.sp.rts = False
            self.sp.open()
            self.sp.reset_input_buffer()
            with self._rx_lock:
                self.rbuf.clear()
                self.cam_jpg_expected = 0
                self._latest_jpg = None
                self._rx_lines.clear()
                self._rx_error = None
            self.conn = True
            self.live_stream = False
            self.pending = None
            self._rx_stop.clear()
            self._rx_thread = threading.Thread(target=self._serial_reader_loop, daemon=True)
            self._rx_thread.start()
            self._log(f'Connected to {port} @ {self.baud} baud')
            self._sync_controls()
            QTimer.singleShot(200, lambda: self._send_raw(CMD_INFO))
        except (SerialException, OSError) as exc:
            QMessageBox.warning(self, 'Connection Failed', str(exc))

    def _disconnect(self):
        if self.live_stream:
            self._send_raw(CMD_ESP_STREAM_OFF)
        self.live_stream = False
        self.pending = None
        self._rx_stop.set()
        if self.sp:
            try:
                self.sp.close()
            except Exception:
                pass
        if self._rx_thread and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=0.3)
        self._rx_thread = None
        self.sp = None
        self.conn = False
        with self._rx_lock:
            self.rbuf.clear()
            self.cam_jpg_expected = 0
            self._latest_jpg = None
            self._rx_lines.clear()
        self.preview.set_badge('OFFLINE', live=False)
        self._log('Disconnected')
        self._sync_controls()

    def _send_raw(self, data):
        if not self.conn or not self.sp:
            return False
        try:
            self.sp.write(data)
            self.sp.flush()
            return True
        except (SerialException, OSError) as exc:
            self._log(f'Serial write error: {exc}', warn=True)
            return False

    def _switch_model(self, model_id):
        if model_id == self.active_model:
            self._apply_model_style(model_id)
            return
        self._apply_model_style(model_id)
        p = self.profile
        if self.conn:
            self._send_raw(p['switch_cmd'])
            self._log(f'Hot-swapped model -> {p["name"]}' + (' (live stream uninterrupted)' if self.live_stream else ''))
            if not self.live_stream and self.image_path:
                QTimer.singleShot(260, self._resend_current_image)

    def _open_image_dialog(self):
        start_dir = str(DEFAULT_DEMO_DIR if DEFAULT_DEMO_DIR.is_dir() else Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, 'Select ImageNet Sample', start_dir, 'Images (*.png *.jpg *.jpeg *.bmp *.webp)'
        )
        if path:
            self._pick_and_send(path)

    def _pick_and_send(self, path):
        if self.live_stream:
            self._toggle_live_camera()
        self.image_path = path
        self.preview.set_pixmap_clean(QPixmap(path))
        self.preview.set_badge(f'IMAGE  ·  {Path(path).name}', live=False)
        self._sync_controls()
        if self.conn:
            self._send_image_file(path)

    def _resend_current_image(self):
        if self.conn and self.image_path and not self.live_stream:
            self._send_image_file(self.image_path)

    def _send_image_file(self, path):
        try:
            raw = preprocess(path, 160, 160)
        except Exception as exc:
            self._log(f'Image load error: {exc}', warn=True)
            return
        self.pending = {'name': Path(path).name, 'model': self.active_model}
        self.top1_lbl.setText('Running Inference…')
        self.top1_sub.setText(f'Sending 160×160 INT8 tensor to {self.profile["name"]}')
        self.rbuf.clear()
        self.cam_jpg_expected = 0
        self._send_raw(packet(raw))

    def _toggle_live_camera(self):
        if not self.conn:
            return
        if self.live_stream:
            self.live_stream = False
            self._send_raw(CMD_ESP_STREAM_OFF)
            self.preview.set_badge('PAUSED', live=False)
            self._log('Live camera stopped')
        else:
            self.live_stream = True
            self.live_frame_count = 0
            self.fps_frames = 0
            self.fps_t0 = time.monotonic()
            self.rbuf.clear()
            self.cam_jpg_expected = 0
            self._send_raw(CMD_ESP_STREAM_ON)
            self.preview.set_badge('● LIVE  ·  640×480', live=True)
            self._log('Live camera started (640×480 hardware JPEG). Switch models anytime without stopping.')
        self._sync_controls()

    def _capture_once(self):
        if not self.conn:
            return
        if self.live_stream:
            self._toggle_live_camera()
        self.pending = {'name': 'ESP32 Snapshot', 'model': self.active_model}
        self.top1_lbl.setText('Capturing…')
        self.preview.set_badge('SNAPSHOT  ·  640×480', live=False)
        self._send_raw(CMD_ESP_CAM_CAPTURE)

    def _serial_reader_loop(self):
        """Dedicated background thread: drains USB CDC at full speed so zero bytes are ever dropped."""
        markers = (b'CAMJPG ', b'IN2 ', b'INFO ', b'CAPS ', b'MODEL ', b'SWITCH ', b'STREAM ', b'READY ', b'FAIL ', b'NACK ')
        buf = bytearray()
        expected = 0
        while not self._rx_stop.is_set():
            sp = self.sp
            if sp is None:
                break
            try:
                chunk = sp.read(max(4096, sp.in_waiting))
            except (SerialException, OSError) as exc:
                with self._rx_lock:
                    self._rx_error = str(exc)
                break
            if not chunk:
                continue
            buf.extend(chunk)
            while buf:
                if expected > 0:
                    if len(buf) < expected:
                        break
                    jpg = bytes(buf[:expected])
                    del buf[:expected]
                    expected = 0
                    # Strict SOI/EOI validation: never display corrupted/truncated grey frames!
                    if len(jpg) > 4 and jpg[0] == 0xFF and jpg[1] == 0xD8 and jpg[-2] == 0xFF and jpg[-1] == 0xD9:
                        with self._rx_lock:
                            self._latest_jpg = jpg
                            if self.live_stream:
                                self.fps_frames += 1
                    continue

                earliest = -1
                for m in markers:
                    idx = buf.find(m)
                    if idx >= 0 and (earliest < 0 or idx < earliest):
                        earliest = idx
                if earliest > 0:
                    del buf[:earliest]
                elif earliest < 0:
                    if len(buf) > 64:
                        del buf[:-16]
                    break

                nl = buf.find(b'\n')
                if nl < 0:
                    break
                line = bytes(buf[:nl]).decode('utf-8', errors='ignore').strip()
                del buf[:nl + 1]
                if not line:
                    continue
                if line.startswith('CAMJPG '):
                    try:
                        n = int(line.split()[1])
                        expected = n if 500 <= n <= 120000 else 0
                    except (IndexError, ValueError):
                        expected = 0
                else:
                    with self._rx_lock:
                        self._rx_lines.append(line)

    def _consume_rx(self):
        if not self.conn:
            return
        with self._rx_lock:
            err = self._rx_error
            self._rx_error = None
            lines = self._rx_lines[:]
            self._rx_lines.clear()
            jpg = self._latest_jpg
            self._latest_jpg = None

        if err:
            self._log(f'Serial read error: {err}', warn=True)
            self._disconnect()
            return

        for line in lines:
            self._handle_line(line)

        if jpg is not None:
            self._show_jpeg(jpg)

    def _show_jpeg(self, jpg_bytes):
        img = QImage.fromData(jpg_bytes, 'JPG')
        if not img.isNull():
            self.preview.set_pixmap_clean(QPixmap.fromImage(img))
            if self.live_stream:
                dt = time.monotonic() - self.fps_t0
                if dt >= 1.0:
                    fps = self.fps_frames / dt
                    self.preview.set_badge(f'● LIVE  ·  {img.width()}×{img.height()}  ·  {fps:.1f} FPS', live=True)
                    self.fps_frames = 0
                    self.fps_t0 = time.monotonic()

    def _handle_line(self, line):
        kind, _, payload = line.partition(' ')
        if kind == 'CAMJPG':
            try:
                self.cam_jpg_expected = int(payload.strip().split()[0])
            except ValueError:
                self.cam_jpg_expected = 0
            return

        if kind == 'IN2':
            res = parse_in2_line(payload)
            if res:
                self._on_result(res)
            return

        if kind == 'SWITCH':
            self._log(f'Board switched: {payload}')
            for tok in payload.split():
                k, sep, v = tok.partition('=')
                if sep and k == 'arena_used_kb':
                    self.kpi_arena.setText(f'{v} KB')
            return

        if kind == 'MODEL':
            self._log(f'Board model: {payload}')
            vals = dict(tok.split('=', 1) for tok in payload.split() if '=' in tok)
            if vals.get('id') in MODEL_PROFILES:
                self._apply_model_style(vals['id'])
            if 'arena_used_kb' in vals:
                self.kpi_arena.setText(f'{vals["arena_used_kb"]} KB')
            return

        if kind in ('INFO', 'CAPS', 'READY', 'STREAM'):
            self._log(f'{kind}: {payload}')
        elif kind in ('FAIL', 'NACK'):
            self._log(f'Board error: {line}', warn=True)

    def _on_result(self, res):
        model_id = res['model'] if res.get('model') in MODEL_PROFILES else self.active_model
        p = MODEL_PROFILES[model_id]
        infer_ms = res['infer_ms']
        label_only = format_label(res['top1'])
        top1_full = f'{label_only} (#{res["top1"]})'

        if self.pending:
            src_name = self.pending['name']
            self.pending = None
        else:
            self.live_frame_count += 1
            src_name = f'Live #{self.live_frame_count:04d}'

        self.top1_lbl.setText(label_only)
        self.top1_sub.setText(f'Class #{res["top1"]}  ·  INT8 Logit Score: {res["score"]:+d}  ·  Source: {src_name}')
        self.kpi_latency.setText(f'{infer_ms:,} ms')
        self.kpi_latency.setStyleSheet(f'color: {p["accent"]}; font-size: 20px; font-weight: 700;')

        for i in range(5):
            if i < len(res['top5']):
                cid = res['top5'][i]
                sc = res['top5_scores'][i]
                self.top5_names[i].setText(f'{i + 1}.  {format_label(cid)}  (#{cid})')
                self.top5_scores[i].setText(f'{sc:+d}')
                self.top5_bars[i].setValue(max(0, min(255, sc + 128)))
            else:
                self.top5_names[i].setText(f'{i + 1}.  —')
                self.top5_scores[i].setText('—')
                self.top5_bars[i].setValue(0)

        ts = datetime.datetime.now().strftime('%H:%M:%S')
        rec = [ts, p['short'], src_name, top1_full, f'{res["score"]:+d}', f'{infer_ms} ms']
        self.history.insert(0, rec)
        self.table.insertRow(0)
        for col, val in enumerate(rec):
            item = QTableWidgetItem(val)
            if col == 1:
                item.setForeground(QColor(p['accent']))
            elif col == 5:
                item.setForeground(QColor('#f8fafc'))
            self.table.setItem(0, col, item)
        self.tabs.setTabText(0, f'History ({len(self.history)})')
        self._sync_controls()

    def _export_csv(self):
        if not self.history:
            return
        default_name = f'MCUNet_ESP32_Demo_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        path, _ = QFileDialog.getSaveFileName(self, 'Export CSV', str(Path.home() / 'Desktop' / default_name), 'CSV (*.csv)')
        if not path:
            return
        with open(path, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['Time', 'Model', 'Source', 'Top-1 Prediction', 'Score', 'Latency'])
            w.writerows(self.history)
        self._log(f'Exported {len(self.history)} rows -> {path}')

    def _clear_history(self):
        self.history.clear()
        self.table.setRowCount(0)
        self.tabs.setTabText(0, 'History (0)')
        self._sync_controls()

    def closeEvent(self, event):
        self._disconnect()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(MODERN_DARK_QSS)
    win = StudioWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
