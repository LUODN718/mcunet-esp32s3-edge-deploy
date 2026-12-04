"""MCUNet Studio: dual-model (VWW / ImageNet IN2) & ESP32 camera inference workbench."""
import csv
import datetime
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import time

from PIL import Image, ImageOps
import serial
from serial import SerialException
from serial.tools import list_ports
from PySide6.QtCore import Qt, QTimer, Signal, QRectF, QSize
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QSizePolicy, QStackedWidget, QTabWidget, QTableWidget,
    QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget, QSplitter,
)

HEADER, RESP_MAGIC = b'\xaa\xbb', b'\xcc\xdd'
CMD_INFO = b'\xa5\x5a\x01'
CMD_SWITCH_VWW = b'\xa5\x5a\x02\x00'
CMD_SWITCH_IN2 = b'\xa5\x5a\x02\x01'
CMD_ESP_CAM_CAPTURE = b'\xa5\x5a\x03'
CMD_ESP_STREAM_ON = b'\xa5\x5a\x05\x01'
CMD_ESP_STREAM_OFF = b'\xa5\x5a\x05\x00'

IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.gif'}

MODEL_PROFILES = {
    'vww': {
        'id': 'vww',
        'name': 'VWW 有人检测 (80×80)',
        'short': 'VWW',
        'w': 80,
        'h': 80,
        'ch': 3,
        'size': 80 * 80 * 3,
        'switch_cmd': CMD_SWITCH_VWW,
    },
    'in2': {
        'id': 'in2',
        'name': 'ImageNet IN2 千类识别 (160×160)',
        'short': 'IN2',
        'w': 160,
        'h': 160,
        'ch': 3,
        'size': 160 * 160 * 3,
        'switch_cmd': CMD_SWITCH_IN2,
    },
}

MODES = {
    'single': '单张图片',
    'folder': '文件夹',
    'loop': '循环测试',
    'camera': 'Mac摄像头',
    'esp_cam_once': 'ESP32拍照',
    'esp_cam_live': 'ESP32实时摄像头',
    'benchmark': '推理基准',
    'selftest': '设备自检',
}

CSV_FIELDS = ['timestamp', 'model', 'mode', 'image', 'result', 'scores', 'infer_ms', 'round_trip_ms']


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


def format_imagenet_label(class_id):
    if 0 <= class_id < len(IMAGENET_LABELS):
        return f'{IMAGENET_LABELS[class_id]} (#{class_id})'
    return f'class_{class_id}'


def checksum(data):
    c = 0
    for b in data:
        c ^= b
    return c & 0xFFFF


def preprocess(path, width, height):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('RGB').resize(
            (width, height), Image.Resampling.BILINEAR
        )
        return bytes((b - 128) & 0xFF for b in image.tobytes())


def packet(data):
    return HEADER + data + struct.pack('<H', checksum(data))


def parse_vww_resp(buf):
    if len(buf) < 6 or buf[4:6] != RESP_MAGIC:
        return None
    return {
        'kind': 'vww',
        'ps': buf[1] - 128,
        'ns': buf[0] - 128,
        'det': buf[1] > buf[0],
        'raw0': buf[0],
        'raw1': buf[1],
        'infer_ms': int.from_bytes(buf[2:4], 'little'),
    }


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
        'top1': top1,
        'score': score,
        'top5': top5[:5],
        'top5_scores': top5_scores[:5],
        'infer_ms': infer_ms,
    }


def text(value, name=None):
    label = QLabel(value)
    if name:
        label.setObjectName(name)
    return label


def button(value, slot, kind=None):
    result = QPushButton(value)
    result.setCursor(Qt.PointingHandCursor)
    if kind:
        result.setObjectName(kind)
    result.clicked.connect(slot)
    return result


def card():
    result = QFrame()
    result.setObjectName('card')
    layout = QVBoxLayout(result)
    layout.setContentsMargins(22, 20, 22, 20)
    layout.setSpacing(10)
    return result, layout


class Preview(QWidget):
    dropped = Signal(str)
    browse = Signal()

    def __init__(self):
        super().__init__()
        self.image = QPixmap()
        self.dragging = False
        self.setAcceptDrops(True)
        self.setMinimumSize(300, 160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip('点击选择图片，或将图片拖到这里（ESP32摄像头画面也在此显示）')

    def show_image(self, image):
        image = image.convert('RGB')
        qimage = QImage(
            image.tobytes(), image.width, image.height, image.width * 3, QImage.Format_RGB888
        ).copy()
        self.image = QPixmap.fromImage(qimage)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setBrush(QColor('#eaf8f5' if self.dragging else '#f4f7f9'))
        painter.setPen(QPen(QColor('#15a58c' if self.dragging else '#dfe7ec'), 1, Qt.DashLine))
        painter.drawRoundedRect(rect, 12, 12)
        if not self.image.isNull():
            scaled = self.image.scaled(
                self.size() - QSize(24, 24), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            painter.drawPixmap(
                (self.width() - scaled.width()) // 2,
                (self.height() - scaled.height()) // 2,
                scaled,
            )
            return
        painter.setFont(QFont('PingFang SC', 13))
        painter.setPen(QColor('#72828f'))
        painter.drawText(self.rect(), Qt.AlignCenter, '点击选择图片 / 拖拽图片 / 点击 ESP32 拍照')

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.browse.emit()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and any(
            Path(u.toLocalFile()).suffix.lower() in IMG_EXTS for u in event.mimeData().urls()
        ):
            self.dragging = True
            self.update()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self.dragging = False
        self.update()

    def dropEvent(self, event):
        self.dragging = False
        self.update()
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if Path(path).suffix.lower() in IMG_EXTS:
                self.dropped.emit(path)
                event.acceptProposedAction()
                break


STYLE = '''
QWidget { font-family: "PingFang SC", "Helvetica Neue"; font-size: 12px; color: #263544; }
QMainWindow, QWidget#workspace { background: #f3f4f6; }
QFrame#card { background: white; border: 1px solid #dce1e6; border-radius: 8px; }
QLabel#sectionTitle { font-size: 14px; font-weight: 600; color: #243647; }
QLabel#muted { font-size: 11px; color: #71808e; }
QLabel#modelBadge { background: #e3f2ee; color: #196b59; border-radius: 4px; padding: 2px 8px; font-weight: 600; font-size: 11px; }
QPushButton { background: white; border: 1px solid #cfd7de; border-radius: 5px; padding: 7px 12px; }
QPushButton:hover { background: #eef2f5; border-color: #a2b0bc; }
QPushButton:pressed { background: #dfe7ed; }
QPushButton:disabled { background: #f6f7f8; border-color: #e2e6ea; color: #9aa5af; }
QPushButton#primary { background: #247e6b; border-color: #247e6b; color: white; font-weight: 600; }
QPushButton#primary:hover { background: #1c6959; }
QPushButton#primary:disabled { background: #b2ccc4; border-color: #b2ccc4; color: white; }
QPushButton#accent { background: #2b6cb0; border-color: #2b6cb0; color: white; font-weight: 600; }
QPushButton#accent:hover { background: #235891; }
QPushButton#accent:disabled { background: #b5cce3; border-color: #b5cce3; color: white; }
QPushButton#danger { color: #ad4c52; }
QPushButton#danger:disabled { color: #aab3ba; }
QComboBox { background: white; border: 1px solid #cfd7de; border-radius: 5px; padding: 6px 10px; min-height: 18px; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView { background: white; color: #263544; selection-background-color: #e3eee9; }
QProgressBar { background: #edf0f3; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }
QProgressBar::chunk { background: #459782; border-radius: 3px; }
QProgressBar#noPerson::chunk { background: #8297ae; }
QProgressBar#subRank::chunk { background: #7f9db5; }
QTabWidget::pane { border: none; background: white; }
QTabBar::tab { background: transparent; color: #7d8994; padding: 3px 14px 9px 0; margin-right: 12px; }
QTabBar::tab:selected { color: #247e6b; font-weight: 600; }
QTableWidget { border: none; background: white; selection-background-color: #e7f1ec; selection-color: #263544; }
QHeaderView::section { background: #f3f5f7; border: none; color: #667684; padding: 7px; font-size: 11px; }
QTableWidget::item { padding: 5px; border-bottom: 1px solid #eef1f4; }
QTextEdit { background: #f6f7f9; border: none; border-radius: 4px; font-family: Menlo; font-size: 10px; padding: 6px; }
QCheckBox { font-size: 11px; color: #71808e; spacing: 5px; }
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: #cbd3da; border-radius: 3px; min-height: 25px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QToolTip { color: #263544; background: white; border: 1px solid #d2d9df; padding: 5px; }
QSplitter::handle:vertical { background: #dfe6ea; height: 8px; }
QSplitter::handle:vertical:hover { background: #247e6b; }
'''


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.sp = None
        self.conn = False
        self.baud = 460800
        self.active_model = 'in2'
        self.port_meta = {}
        self.device_profile = {}
        self.device_caps = {}
        self.rbuf = bytearray()
        self.cam_jpg_expected = 0
        self.pending = None
        self.info_pending = None
        self.switch_pending = None
        self.image_path = None
        self.folder_imgs = []
        self.folder_idx = 0
        self.loop_data = None
        self.stats = {'done': 0, 'person': 0, 'no_person': 0, 'err': 0, 'infer_sum': 0}
        self.history = []
        self.bench_count = 0
        self.bench_times = []
        self.bench_source = '内置灰度测试图'
        self._mode = None
        self._cap = None
        self._cam_frame = 0
        self._esp_cam_frame = 0
        self.recording = False
        self.rec_file = None
        self.rec_writer = None

        self.setWindowTitle('MCUNet Studio · 双模型 & ESP32 摄像头推理工作台')
        self.resize(1120, 800)
        self.setMinimumSize(960, 720)
        self._ui()

        self._rt = QTimer(self)
        self._rt.setInterval(10)
        self._rt.timeout.connect(self._read)
        self._rt.start()

        self._stimer = QTimer(self)
        self._stimer.setInterval(600)
        self._stimer.timeout.connect(self._tick)

        self.refresh_ports()
        self._apply_model_ui(self.active_model, send_to_board=False)
        self._sync_controls()
        self._log('工作台已就绪：支持 VWW (80×80) 与 ImageNet IN2 (160×160) 双模型热切换及 ESP32 板载摄像头实时识别。')

    @property
    def profile(self):
        return MODEL_PROFILES[self.active_model]

    def _ui(self):
        root = QWidget()
        root.setObjectName('workspace')
        self.setCentralWidget(root)
        body = QVBoxLayout(root)
        body.setContentsMargins(16, 14, 16, 12)
        body.setSpacing(10)

        # Top connection + model selector bar
        connection, cl = card()
        cl.setContentsMargins(14, 10, 14, 10)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(text('串口'))
        self.pcb = QComboBox()
        self.pcb.setMinimumWidth(210)
        self.pcb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.pcb.setMinimumContentsLength(14)
        self.pcb.currentIndexChanged.connect(
            lambda: self.pcb.setToolTip(self.pcb.currentData() or '未发现串口')
        )
        row.addWidget(self.pcb, 1)

        row.addWidget(text('波特率'))
        self.bcb = QComboBox()
        self.bcb.addItems(['460800', '921600', '115200'])
        self.bcb.setFixedWidth(96)
        self.bcb.currentTextChanged.connect(lambda value: setattr(self, 'baud', int(value)))
        row.addWidget(self.bcb)

        row.addWidget(text('模型'))
        self.mcb = QComboBox()
        self.mcb.addItem(MODEL_PROFILES['in2']['name'], 'in2')
        self.mcb.addItem(MODEL_PROFILES['vww']['name'], 'vww')
        self.mcb.setMinimumWidth(215)
        self.mcb.currentIndexChanged.connect(self._on_model_combo_changed)
        row.addWidget(self.mcb)

        self.rbtn = button('刷新', self.refresh_ports)
        self.cbtn = button('连接设备', self._toggle, 'primary')
        self.infobtn = button('设备信息', self._request_hardware_info)
        for w in (self.rbtn, self.cbtn, self.infobtn):
            row.addWidget(w)

        self.status_pill = text('未连接', 'muted')
        self.status_pill.setMinimumWidth(64)
        self.status_pill.setAlignment(Qt.AlignCenter)
        row.addWidget(self.status_pill)
        cl.addLayout(row)
        body.addWidget(connection)

        # Upper workbench
        upper = QWidget()
        upper_layout = QVBoxLayout(upper)
        upper_layout.setContentsMargins(0, 0, 0, 0)
        upper_layout.setSpacing(10)
        upper.setMinimumHeight(330)

        middle = QHBoxLayout()
        middle.setSpacing(12)

        # Left: preview card
        input_card, il = card()
        il.setContentsMargins(16, 14, 16, 14)
        title_row = QHBoxLayout()
        title_row.addWidget(text('画面与图片预览', 'sectionTitle'))
        title_row.addStretch()
        self.input_spec_lbl = text('输入 160 × 160 · RGB', 'modelBadge')
        title_row.addWidget(self.input_spec_lbl)
        il.addLayout(title_row)

        self.prev = Preview()
        self.prev.browse.connect(self._sel_img)
        self.prev.dropped.connect(self._select_image)
        il.addWidget(self.prev, 1)

        info = QHBoxLayout()
        self.ilbl = text('未选择图片（或点击下方 ESP32 拍照）', 'muted')
        self.ilbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        info.addWidget(self.ilbl, 1)
        self.image_info = text('', 'muted')
        info.addWidget(self.image_info)
        il.addLayout(info)

        actions = QHBoxLayout()
        self.selbtn = button('选择图片…', self._sel_img)
        self.sendbtn = button('发送图片推理', self._send_one, 'primary')
        self.espcam_once_btn = button('ESP32 拍照识别', self._esp_cam_once, 'accent')
        actions.addWidget(self.selbtn)
        actions.addWidget(self.sendbtn, 1)
        actions.addWidget(self.espcam_once_btn, 1)
        il.addLayout(actions)
        middle.addWidget(input_card, 3)

        # Right: dual-mode result card (QStackedWidget)
        result_card, rl = card()
        rl.setContentsMargins(18, 14, 18, 14)
        rl.setSpacing(8)
        rheader = QHBoxLayout()
        rheader.addWidget(text('推理结果', 'sectionTitle'))
        rheader.addStretch()
        self.result_model_badge = text('ImageNet IN2', 'modelBadge')
        rheader.addWidget(self.result_model_badge)
        rl.addLayout(rheader)

        self.result_stack = QStackedWidget()

        # Page 0: VWW binary result panel
        vww_page = QWidget()
        vl = QVBoxLayout(vww_page)
        vl.setContentsMargins(0, 4, 0, 0)
        vl.setSpacing(10)
        vl.addStretch(1)
        self.rlbl = text('等待推理')
        self.rlbl.setAlignment(Qt.AlignCenter)
        self.rlbl.setStyleSheet('font-size: 22px; font-weight: 600; color: #25394b;')
        self.rlbl.setMinimumHeight(34)
        vl.addWidget(self.rlbl)
        self.result_hint = text('连接设备后，可拍照或发送图片推理', 'muted')
        self.result_hint.setAlignment(Qt.AlignCenter)
        vl.addWidget(self.result_hint)
        vl.addStretch(1)
        self.score_labels, self.score_bars = [], []
        for idx, label in enumerate(['有人 (Person)', '无人 (No Person)']):
            score_row = QHBoxLayout()
            score_row.addWidget(text(label))
            score_row.addStretch()
            value = text('—')
            self.score_labels.append(value)
            score_row.addWidget(value)
            vl.addLayout(score_row)
            bar = QProgressBar()
            bar.setRange(0, 255)
            bar.setValue(0)
            bar.setTextVisible(False)
            if idx:
                bar.setObjectName('noPerson')
            self.score_bars.append(bar)
            vl.addWidget(bar)
        vl.addWidget(text('VWW 原始 INT8 分数，较高一类为检测结果。', 'muted'))
        self.result_stack.addWidget(vww_page)

        # Page 1: ImageNet IN2 Top-5 result panel
        in2_page = QWidget()
        nl = QVBoxLayout(in2_page)
        nl.setContentsMargins(0, 4, 0, 0)
        nl.setSpacing(7)
        self.in2_top1_lbl = text('等待 ImageNet 推理')
        self.in2_top1_lbl.setAlignment(Qt.AlignCenter)
        self.in2_top1_lbl.setWordWrap(True)
        self.in2_top1_lbl.setStyleSheet('font-size: 19px; font-weight: 600; color: #1a6d5a;')
        self.in2_top1_lbl.setMinimumHeight(36)
        nl.addWidget(self.in2_top1_lbl)
        self.in2_hint = text('160×160 · 1000 类 ImageNet INT8 识别', 'muted')
        self.in2_hint.setAlignment(Qt.AlignCenter)
        nl.addWidget(self.in2_hint)
        nl.addSpacing(4)
        self.in2_name_labels, self.in2_score_labels, self.in2_bars = [], [], []
        for rank in range(5):
            rrow = QHBoxLayout()
            name_lbl = text(f'Top-{rank + 1}  —')
            name_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            score_lbl = text('—', 'muted')
            rrow.addWidget(name_lbl, 1)
            rrow.addWidget(score_lbl)
            nl.addLayout(rrow)
            bar = QProgressBar()
            bar.setRange(0, 255)
            bar.setValue(0)
            bar.setTextVisible(False)
            if rank > 0:
                bar.setObjectName('subRank')
            nl.addWidget(bar)
            self.in2_name_labels.append(name_lbl)
            self.in2_score_labels.append(score_lbl)
            self.in2_bars.append(bar)
        nl.addStretch(1)
        self.result_stack.addWidget(in2_page)

        rl.addWidget(self.result_stack, 1)

        # Shared metrics row
        stat_row = QHBoxLayout()
        self.metric_done = text('0')
        self.metric_infer = text('—')
        self.metric_err = text('0')
        for lbl, val_widget in [('完成', self.metric_done), ('平均推理', self.metric_infer), ('异常', self.metric_err)]:
            stat_row.addWidget(text(lbl, 'muted'))
            stat_row.addWidget(val_widget)
            stat_row.addSpacing(10)
        stat_row.addStretch()
        rl.addLayout(stat_row)
        middle.addWidget(result_card, 2)
        upper_layout.addLayout(middle, 4)

        # Modes bar
        modes = QHBoxLayout()
        modes.setSpacing(8)
        self.espcam_live_btn = button('ESP32 实时摄像头', self._start_esp_cam_live, 'accent')
        self.fbtn = button('文件夹批量…', self._start_folder)
        self.loopbtn = button('循环当前图片', self._start_loop)
        self.cambtn = button('Mac 摄像头', self._start_cam)
        self.camera_available = all(importlib.util.find_spec(m) for m in ('cv2', 'numpy'))
        if not self.camera_available:
            self.cambtn.hide()
        self.selftestbtn = button('设备自检', self._start_self_test)
        self.benchbtn = button('推理基准', self._start_benchmark)
        self.stopbtn = button('停止', self._stop, 'danger')
        for widget in (
            self.espcam_live_btn, self.fbtn, self.loopbtn, self.cambtn,
            self.selftestbtn, self.benchbtn, self.stopbtn,
        ):
            modes.addWidget(widget)
        self.mode_label = text('单张模式', 'muted')
        modes.addWidget(self.mode_label)
        modes.addStretch()
        upper_layout.addLayout(modes)

        # Bottom history & logs card
        bottom, bl = card()
        bl.setContentsMargins(14, 10, 14, 10)
        bl.setSpacing(8)
        controls = QHBoxLayout()
        controls.addWidget(text('运行记录', 'sectionTitle'))
        controls.addStretch()
        self.debug_check = QCheckBox('串口原始数据')
        controls.addWidget(self.debug_check)
        self.recbtn = button('实时记录…', self._toggle_record)
        self.exportbtn = button('导出 CSV…', self._export)
        self.lbtn = button('清空当前页', self._clear_view)
        for widget in (self.recbtn, self.exportbtn, self.lbtn):
            controls.addWidget(widget)
        bl.addLayout(controls)

        self.tabs = QTabWidget()
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['时间', '模型', '来源', '识别结果', '分数', '板端 / 总耗时'])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setMinimumHeight(70)
        self.tabs.addTab(self.table, '结果历史  0')

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.log.setMinimumHeight(140)
        self.log.document().setMaximumBlockCount(600)
        self.tabs.addTab(self.log, '运行日志')
        bl.addWidget(self.tabs, 1)
        self.recpath_lbl = text('可导出本次会话的推理结果（支持 VWW 与 ImageNet IN2）。', 'muted')
        bl.addWidget(self.recpath_lbl)
        bottom.setMinimumHeight(200)

        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        splitter.addWidget(upper)
        splitter.addWidget(bottom)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 240])
        body.addWidget(splitter, 1)

        self.footer = text('就绪 · 连接设备后开始', 'muted')
        self.footer.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        body.addWidget(self.footer)

    def _on_model_combo_changed(self):
        model_id = self.mcb.currentData()
        if not model_id or model_id == self.active_model:
            return
        if self._mode or self.pending:
            self._stop()
        self._apply_model_ui(model_id, send_to_board=self.conn)

    def _apply_model_ui(self, model_id, send_to_board=False):
        self.active_model = model_id
        p = self.profile
        idx = self.mcb.findData(model_id)
        if idx >= 0 and self.mcb.currentIndex() != idx:
            self.mcb.blockSignals(True)
            self.mcb.setCurrentIndex(idx)
            self.mcb.blockSignals(False)

        self.input_spec_lbl.setText(f'输入 {p["w"]} × {p["h"]} · RGB INT8')
        self.result_model_badge.setText('VWW 有人检测' if model_id == 'vww' else 'ImageNet IN2')
        self.result_stack.setCurrentIndex(0 if model_id == 'vww' else 1)
        if self.image_path:
            self._show_image(self.image_path)

        if send_to_board and self.conn and self.sp:
            try:
                self.switch_pending = {'model': model_id, 'started': time.monotonic()}
                self.sp.write(p['switch_cmd'])
                self.sp.flush()
                self._log(f'已向 ESP32 发送热切换指令 → {p["name"]}')
            except (SerialException, OSError) as exc:
                self.switch_pending = None
                self._log(f'发送模型切换指令失败：{exc}', True)
        else:
            self._log(f'界面已切换至：{p["name"]}')
        self._sync_controls()

    def refresh_ports(self):
        selected = self.pcb.currentData()
        self.pcb.clear()
        self.port_meta = {}
        ports = sorted(
            list_ports.comports(),
            key=lambda port: ('usb' not in port.device.lower(), port.device),
        )
        for port in ports:
            self.port_meta[port.device] = port
            name = f'{port.description} · {port.device.rsplit("/", 1)[-1]}'
            self.pcb.addItem(name, port.device)
        index = self.pcb.findData(selected)
        if index >= 0:
            self.pcb.setCurrentIndex(index)
        if not ports:
            self.pcb.addItem('未发现串口设备', None)

    def _sync_controls(self):
        running = self._mode is not None
        busy = self.pending is not None or self.info_pending is not None or self.switch_pending is not None
        self.cbtn.setText('断开连接' if self.conn else '连接设备')
        self.pcb.setEnabled(not self.conn)
        self.bcb.setEnabled(not self.conn)
        self.rbtn.setEnabled(not self.conn)
        self.mcb.setEnabled(not running and not busy)
        self.sendbtn.setEnabled(self.conn and self.image_path is not None and not running and not busy)
        self.espcam_once_btn.setEnabled(self.conn and not running and not busy)
        self.espcam_live_btn.setEnabled(self.conn and not running and not busy)
        self.selbtn.setEnabled(not running and not busy)
        self.prev.setEnabled(not running and not busy)
        self.fbtn.setEnabled(self.conn and not running and not busy)
        self.loopbtn.setEnabled(self.conn and self.image_path is not None and not running and not busy)
        self.cambtn.setEnabled(self.conn and self.camera_available and not running and not busy)
        self.infobtn.setEnabled(self.conn and not running and not busy)
        self.selftestbtn.setEnabled(self.conn and not running and not busy)
        self.benchbtn.setEnabled(self.conn and not running and not busy)
        self.stopbtn.setEnabled(running)
        self.exportbtn.setEnabled(bool(self.history))
        if self._mode == 'folder':
            self.mode_label.setText(f'批量 {self.folder_idx} / {len(self.folder_imgs)}')
        else:
            self.mode_label.setText(MODES.get(self._mode, '单张模式') + (' · 运行中' if running else ''))
        self.status_pill.setText('● 已连接' if self.conn else '未连接')
        self.status_pill.setStyleSheet('color: #247e6b; font-weight: 600;' if self.conn else '')

    def _toggle(self):
        if self.conn:
            self._disconnect()
            return
        port = self.pcb.currentData()
        if not port:
            QMessageBox.information(self, '连接设备', '请先插入 ESP32 开发板，再刷新串口列表。')
            return
        try:
            if sys.platform == 'darwin' and self.baud == 921600 and 'usbserial' in port.lower():
                self.baud = 460800
                self.bcb.setCurrentText('460800')
                self._log('检测到 macOS CH340，自动切换到 460800 baud')
            self.sp = serial.Serial()
            self.sp.port = port
            self.sp.baudrate = self.baud
            self.sp.timeout = 0
            self.sp.write_timeout = 3
            self.sp.dtr = False
            self.sp.rts = False
            self.sp.open()
            self.sp.reset_input_buffer()
            self.rbuf.clear()
            self.cam_jpg_expected = 0
            self.conn = True
            self.footer.setText(f'已连接 {port}  ·  {self.baud:,} baud  ·  当前模型 {self.profile["short"]}')
            self._log(f'设备连接成功：{port} @ {self.baud}')
            self._sync_controls()
            QTimer.singleShot(250, self._request_hardware_info)
        except (SerialException, OSError) as exc:
            self._log(f'连接失败：{exc}', True)
            QMessageBox.warning(self, '连接失败', str(exc))

    def _disconnect(self):
        self._stop()
        self.info_pending = None
        self.switch_pending = None
        self.cam_jpg_expected = 0
        if self.pending:
            self._fail_pending('连接已断开，本次推理未完成')
        if self.sp:
            self.sp.close()
        self.sp = None
        self.conn = False
        self.rbuf.clear()
        self.device_profile = {}
        self.device_caps = {}
        self.footer.setText('设备已断开')
        self._log('设备已断开')
        self._sync_controls()

    def _sel_img(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '选择图片', str(Path.home()), '图片 (*.png *.jpg *.jpeg *.bmp *.gif)'
        )
        if path:
            self._select_image(path)

    def _select_image(self, path):
        if self._mode or self.pending:
            return
        self._show_image(path)
        self._sync_controls()

    def _show_image(self, path):
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert('RGB')
                width, height = image.size
                image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
                self.prev.show_image(image)
            self.image_path = str(path)
            p = self.profile
            self.ilbl.setText(Path(path).name)
            self.ilbl.setToolTip(str(path))
            self.image_info.setText(f'{width} × {height} → {p["w"]} × {p["h"]}')
            self.footer.setText(f'已选择 {Path(path).name}  ·  {p["short"]} ({p["w"]}×{p["h"]})')
            return True
        except Exception as exc:
            self._log(f'无法读取图片：{exc}', True)
            return False

    def _load(self, path):
        try:
            p = self.profile
            return preprocess(path, p['w'], p['h'])
        except Exception as exc:
            self._error(f'图片处理失败：{exc}')
            return None

    def _send_one(self):
        if self.image_path and self.conn and not self.pending:
            data = self._load(self.image_path)
            if data is not None:
                self._write(data, Path(self.image_path).name, 'single')

    def _esp_cam_once(self):
        if not self.conn or self.pending or self._mode:
            return
        self._esp_cam_frame += 1
        self._send_esp_cam_cmd(f'ESP32抓拍 #{self._esp_cam_frame:03d}', 'esp_cam_once')

    def _start_esp_cam_live(self):
        if not self.conn or self.pending or self._mode:
            return
        self._esp_cam_frame = 0
        self._mode = 'esp_cam_live'
        self.rbuf.clear()
        self.cam_jpg_expected = 0
        try:
            self.sp.reset_input_buffer()
            self.sp.write(CMD_ESP_STREAM_ON)
            self.sp.flush()
            self._log(f'已启动 ESP32 双核异步实时流 [{self.profile["short"]}]（画面与AI并行）')
        except (SerialException, OSError) as exc:
            self._mode = None
            self._error(f'启动实时流失败：{exc}')
        self._sync_controls()

    def _send_esp_cam_cmd(self, name, mode):
        if not self.conn or self.pending:
            return False
        self.rbuf.clear()
        self.cam_jpg_expected = 0
        try:
            self.sp.reset_input_buffer()
            self.pending = {
                'name': name,
                'mode': mode,
                'model': self.active_model,
                'started': time.monotonic(),
            }
            self.sp.write(CMD_ESP_CAM_CAPTURE)
            self.sp.flush()
            self._set_waiting_ui('ESP32 摄像头采集中…', '等待板载摄像头抓拍并推理')
            self._log(f'触发 ESP32 摄像头：{name} [{self.profile["short"]}]')
            self._sync_controls()
            return True
        except (SerialException, OSError) as exc:
            self._fail_pending(f'触发板载摄像头失败：{exc}')
            self._stop()
            return False

    def _request_hardware_info(self):
        if not self.conn or self.pending or self.info_pending:
            return
        try:
            self.info_pending = time.monotonic()
            self.sp.write(CMD_INFO)
            self.sp.flush()
            self._log('正在读取设备信息…')
            self._sync_controls()
        except (SerialException, OSError) as exc:
            self.info_pending = None
            self._log(f'读取设备信息失败：{exc}', True)

    def _start_benchmark(self):
        if not self.conn:
            return
        p = self.profile
        if self.image_path:
            self.loop_data = self._load(self.image_path)
            if self.loop_data is None:
                return
            self.bench_source = Path(self.image_path).name
        else:
            self.loop_data = bytes(p['size'])
            self.bench_source = '内置灰度测试图'
            self._log(f'未选择图片，推理基准使用 {p["w"]}×{p["h"]} 内置灰度测试图')
        self.bench_count = 0
        self.bench_times = []
        self._start_mode('benchmark')

    def _start_self_test(self):
        if not self.conn or self.pending or self._mode:
            return
        p = self.profile
        self._write(bytes(p['size']), f'内置灰度({p["w"]}×{p["h"]})', 'selftest')

    def _set_waiting_ui(self, title, hint):
        if self.active_model == 'vww':
            self.rlbl.setText(title)
            self.result_hint.setText(hint)
        else:
            self.in2_top1_lbl.setText(title)
            self.in2_hint.setText(hint)

    def _write(self, data, name, mode):
        if not self.conn or self.pending:
            return False
        self.rbuf.clear()
        self.cam_jpg_expected = 0
        try:
            self.sp.reset_input_buffer()
            self.pending = {
                'name': name,
                'mode': mode,
                'model': self.active_model,
                'started': time.monotonic(),
            }
            frame = packet(data)
            if self.sp.write(frame) != len(frame):
                raise SerialException('图片未完整发送')
            self._set_waiting_ui('正在推理…', '等待 ESP32 返回结果')
            self.footer.setText(f'已发送 {name}  ·  {len(data):,} 字节')
            self._log(f'发送图片：{name} [{self.profile["short"]} · {MODES[mode]}]')
            self._sync_controls()
            return True
        except (SerialException, OSError) as exc:
            self._fail_pending(f'发送失败：{exc}')
            self._stop()
            return False

    def _read(self):
        if not self.conn or not self.sp:
            return
        try:
            if self.sp.in_waiting:
                chunk = self.sp.read(self.sp.in_waiting)
                self.rbuf.extend(chunk)
                if self.debug_check.isChecked():
                    self._log(f'RX [{len(chunk)}] {chunk[:48].hex(" ")}')
                self._process_rx_buffer()

            now = time.monotonic()
            if self.info_pending and now - self.info_pending > 2.5:
                self.info_pending = None
                self._log('当前固件未返回硬件信息（A5 5A 01）。', True)
                self._sync_controls()
            if self.switch_pending and now - self.switch_pending['started'] > 3.0:
                target = self.switch_pending['model']
                self.switch_pending = None
                self._log(f'未收到板端切换确认（当前固件可能为单模型版，界面已切至 {MODEL_PROFILES[target]["short"]}）。', True)
                self._sync_controls()
            if self.pending and now - self.pending['started'] > 12.0:
                msg = (
                    '设备自检超时：未收到有效推理结果。'
                    if self.pending['mode'] == 'selftest'
                    else '等待结果超时。请检查波特率、当前模型选择和板端固件。'
                )
                self._fail_pending(msg)
                self._stop()
        except (SerialException, OSError) as exc:
            self.info_pending = None
            self.switch_pending = None
            self._log(f'串口读取失败：{exc}', True)
            self._disconnect()

    def _process_rx_buffer(self):
        line_prefixes = (
            b'CAMJPG ', b'IN2 ', b'VWW ', b'INFO ', b'CAPS ', b'MODEL ',
            b'SWITCH ', b'STREAM ', b'READY ', b'ACK ', b'NACK ', b'FAIL ',
        )
        while self.rbuf:
            # 1. Binary JPEG payload from ESP32 camera
            if self.cam_jpg_expected > 0:
                if len(self.rbuf) < self.cam_jpg_expected:
                    return
                jpg_bytes = bytes(self.rbuf[:self.cam_jpg_expected])
                del self.rbuf[:self.cam_jpg_expected]
                self.cam_jpg_expected = 0
                self._show_esp_cam_jpeg(jpg_bytes)
                continue

            # 2. Check earliest ASCII protocol line FIRST (prevents JPEG/text collision)
            line_pos = -1
            for prefix in line_prefixes:
                idx = self.rbuf.find(prefix)
                if idx >= 0 and (line_pos < 0 or idx < line_pos):
                    line_pos = idx

            # 3. Check VWW 6-byte binary result frame ONLY for UART image send mode
            vww_pos = -1
            if (self.pending and self.pending.get('model') == 'vww'
                    and self.pending.get('mode') not in ('esp_cam_once', 'esp_cam_live')):
                magic_idx = self.rbuf.find(RESP_MAGIC)
                if magic_idx >= 4:
                    vww_pos = magic_idx - 4

            if vww_pos >= 0 and (line_pos < 0 or vww_pos < line_pos):
                frame = bytes(self.rbuf[vww_pos:vww_pos + 6])
                del self.rbuf[:vww_pos + 6]
                res = parse_vww_resp(frame)
                if res and self.pending:
                    self._on_vww_result(res)
                continue

            if line_pos >= 0:
                nl = self.rbuf.find(b'\n', line_pos)
                if nl < 0:
                    if line_pos > 0:
                        del self.rbuf[:line_pos]
                    return
                raw_line = bytes(self.rbuf[line_pos:nl]).decode('ascii', 'replace').strip()
                del self.rbuf[:nl + 1]
                self._handle_ascii_line(raw_line)
                continue

            if len(self.rbuf) > 256:
                del self.rbuf[:-32]
            return

    def _show_esp_cam_jpeg(self, jpg_bytes):
        try:
            with Image.open(io.BytesIO(jpg_bytes)) as img:
                img = img.convert('RGB')
                w, h = img.size
                self.prev.show_image(img)
            p = self.profile
            name = self.pending['name'] if self.pending else 'ESP32 摄像头'
            self.ilbl.setText(name)
            self.image_info.setText(f'ESP32 实拍 {w}×{h} ({len(jpg_bytes):,} B) → {p["w"]}×{p["h"]}')
        except Exception as exc:
            self._log(f'ESP32 JPEG 画面解码失败：{exc}', True)

    def _handle_ascii_line(self, line):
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
                if not self.pending and self._mode == 'esp_cam_live':
                    self._esp_cam_frame += 1
                    self.pending = {
                        'name': f'ESP32实时 #{self._esp_cam_frame:04d}',
                        'mode': 'esp_cam_live',
                        'model': 'in2',
                        'started': time.monotonic() - res['infer_ms'] / 1000.0,
                    }
                if self.pending:
                    self._on_in2_result(res)
            return

        if kind == 'VWW':
            vals = {}
            for tok in payload.split():
                k, sep, v = tok.partition('=')
                if sep:
                    vals[k] = v
            if 'person' in vals and 'no_person' in vals:
                ps = int(vals['person'])
                ns = int(vals['no_person'])
                infer_ms = int(vals.get('infer_ms', '0'))
                res = {
                    'kind': 'vww',
                    'ps': ps,
                    'ns': ns,
                    'det': ps > ns,
                    'raw0': max(0, min(255, ns + 128)),
                    'raw1': max(0, min(255, ps + 128)),
                    'infer_ms': infer_ms,
                }
                if not self.pending and self._mode == 'esp_cam_live':
                    self._esp_cam_frame += 1
                    self.pending = {
                        'name': f'ESP32实时 #{self._esp_cam_frame:04d}',
                        'mode': 'esp_cam_live',
                        'model': 'vww',
                        'started': time.monotonic() - infer_ms / 1000.0,
                    }
                if self.pending:
                    self._on_vww_result(res)
            return

        if kind == 'STREAM':
            self._log(f'板端视频流状态：{payload}')
            return

        if kind == 'SWITCH':
            self.switch_pending = None
            if 'ok' in payload:
                self._log(f'板端模型热切换成功：{payload}')
                self.footer.setText(f'板端已切换至 {self.profile["name"]}')
            else:
                self._log(f'板端模型切换失败：{payload}', True)
            self._sync_controls()
            return

        if kind in ('INFO', 'CAPS', 'MODEL'):
            values = {}
            for token in payload.split():
                k, sep, v = token.partition('=')
                if sep:
                    values[k] = v
            if kind == 'INFO':
                self.info_pending = None
                self.device_profile.update(values)
                self._log(f'硬件信息：{payload}')
            elif kind == 'CAPS':
                self.device_caps.update(values)
                self._log(f'设备能力：{payload}')
            else:
                self.device_profile.update({f'model_{k}': v for k, v in values.items()})
                self._log(f'当前模型：{payload}')
                board_model = values.get('id') or values.get('active')
                if board_model in MODEL_PROFILES and board_model != self.active_model:
                    self._apply_model_ui(board_model, send_to_board=False)
            self._sync_controls()
            return

        if kind == 'READY':
            self._log(f'板端就绪：{payload}')
            return
        if kind == 'ACK':
            self._log(f'ACK：{payload}')
            return
        if kind in ('NACK', 'FAIL'):
            if self.pending:
                self._fail_pending(f'板端返回错误：{line}')
                if self._mode != 'esp_cam_live':
                    self._stop()
            else:
                self._log(f'板端提示：{line}', True)

    def _on_vww_result(self, result):
        pending, self.pending = self.pending, None
        elapsed = (time.monotonic() - pending['started']) * 1000
        infer_ms = result['infer_ms']
        if pending['mode'] == 'benchmark':
            self.bench_count += 1
            self.bench_times.append(infer_ms)

        detected = result['det']
        label = '检测到人 (PERSON)' if detected else '未检测到人 (NO PERSON)'
        self.stats['done'] += 1
        self.stats['person' if detected else 'no_person'] += 1
        self.stats['infer_sum'] += infer_ms

        self.rlbl.setText('检测到人' if detected else '未检测到人')
        self.rlbl.setStyleSheet(
            f'font-size: 22px; font-weight: 600; color: {"#15957d" if detected else "#6c849d"};'
        )
        self.result_hint.setText(f'板端推理 {infer_ms} ms · 总耗时 {elapsed:.0f} ms')
        for val_lbl, bar, score, raw in zip(
            self.score_labels, self.score_bars,
            [result['ps'], result['ns']], [result['raw1'], result['raw0']],
        ):
            val_lbl.setText(f'{score:+d}')
            bar.setValue(raw)

        score_txt = f'{result["ps"]:+d} / {result["ns"]:+d}'
        self._record_history('VWW', pending, label, score_txt, infer_ms, elapsed, highlight=detected)
        self._after_inference_common(pending, label, infer_ms, elapsed)

    def _on_in2_result(self, result):
        pending, self.pending = self.pending, None
        elapsed = (time.monotonic() - pending['started']) * 1000
        infer_ms = result['infer_ms']
        if pending['mode'] == 'benchmark':
            self.bench_count += 1
            self.bench_times.append(infer_ms)

        self.stats['done'] += 1
        self.stats['infer_sum'] += infer_ms

        top1_text = format_imagenet_label(result['top1'])
        self.in2_top1_lbl.setText(top1_text)
        self.in2_hint.setText(f'Top-1 分数 {result["score"]:+d} · 板端推理 {infer_ms} ms · 总耗时 {elapsed:.0f} ms')

        for i in range(5):
            if i < len(result['top5']):
                cid = result['top5'][i]
                sc = result['top5_scores'][i]
                self.in2_name_labels[i].setText(f'Top-{i + 1}  {format_imagenet_label(cid)}')
                self.in2_score_labels[i].setText(f'{sc:+d}')
                self.in2_bars[i].setValue(max(0, min(255, sc + 128)))
            else:
                self.in2_name_labels[i].setText(f'Top-{i + 1}  —')
                self.in2_score_labels[i].setText('—')
                self.in2_bars[i].setValue(0)

        self._record_history('IN2', pending, top1_text, f'{result["score"]:+d}', infer_ms, elapsed, highlight=True)
        self._after_inference_common(pending, top1_text, infer_ms, elapsed)

    def _record_history(self, model_short, pending, label, score_txt, infer_ms, elapsed, highlight=False):
        timestamp = datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
        record = [
            timestamp, model_short, pending['mode'], pending['name'],
            label, score_txt, infer_ms, round(elapsed, 1),
        ]
        self.history.append(record)
        if self.recording:
            try:
                self.rec_writer.writerow(record)
                self.rec_file.flush()
            except OSError as exc:
                self._stop_record()
                self._log(f'记录写入失败：{exc}', True)

        self.table.insertRow(0)
        row_values = [
            timestamp[11:19], model_short, pending['name'],
            label, score_txt, f'{infer_ms} / {elapsed:.0f} ms',
        ]
        for col, value in enumerate(row_values):
            item = QTableWidgetItem(value)
            item.setToolTip(str(value))
            if col == 3:
                item.setForeground(QColor('#16836c' if highlight else '#6e87a2'))
            self.table.setItem(0, col, item)
        if self.table.rowCount() > 300:
            self.table.removeRow(300)
        self.tabs.setTabText(0, f'结果历史  {len(self.history)}')

    def _after_inference_common(self, pending, label, infer_ms, elapsed):
        self._update_stats()
        self._log(f'[{self.profile["short"]}] {pending["name"]} → {label} | 板端 {infer_ms} ms / 总 {elapsed:.0f} ms')
        if pending['mode'] == 'selftest':
            self._log(f'设备自检通过：推理 {infer_ms} ms，收发耗时 {elapsed:.0f} ms')
        if pending['mode'] == 'benchmark' and self.bench_count >= 5:
            avg = sum(self.bench_times) / len(self.bench_times)
            fps = 1000.0 / avg if avg > 0 else 0.0
            self._stop()
            self._log(f'推理基准完成：5 次平均板端推理 {avg:.1f} ms（约 {fps:.2f} FPS）')
        self.footer.setText(f'{pending["name"]}  ·  {label}  ·  板端 {infer_ms} ms')
        self._sync_controls()

    def _update_stats(self):
        done = self.stats['done']
        self.metric_done.setText(str(done))
        self.metric_infer.setText(f'{self.stats["infer_sum"] / done:.0f} ms' if done else '—')
        self.metric_err.setText(str(self.stats['err']))

    def _error(self, message):
        self.stats['err'] += 1
        self._update_stats()
        self._log(message, True)
        self.footer.setText(message)

    def _fail_pending(self, message):
        self.pending = None
        self._set_waiting_ui('推理未完成', '请查看运行日志')
        self._error(message)
        self._sync_controls()

    def _start_folder(self):
        folder = QFileDialog.getExistingDirectory(self, '选择图片文件夹', str(Path.home()))
        if not folder:
            return
        self.folder_imgs = sorted(
            p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
        )
        if not self.folder_imgs:
            QMessageBox.information(self, '批量推理', '该文件夹内没有支持的图片。')
            return
        self.folder_idx = 0
        self._start_mode('folder')

    def _start_loop(self):
        if not self.image_path:
            return
        self.loop_data = self._load(self.image_path)
        if self.loop_data is not None:
            self._start_mode('loop')

    def _start_cam(self):
        if not self.camera_available:
            return
        import cv2
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            QMessageBox.warning(self, '摄像头', '无法打开 Mac 摄像头，请检查权限。')
            return
        self._cam_frame = 0
        self._start_mode('camera')

    def _start_mode(self, mode):
        if not self.conn:
            return
        self._mode = mode
        interval = 30 if mode in ('camera', 'esp_cam_live') else 500
        self._stimer.start(interval)
        self._sync_controls()
        self._log(f'开始{MODES[mode]}推理 [{self.profile["short"]}]')
        self._tick()

    def _tick(self):
        if self.pending or not self.conn:
            return
        if self._mode == 'esp_cam_live':
            self._esp_cam_frame += 1
            self._send_esp_cam_cmd(f'ESP32实时 #{self._esp_cam_frame:04d}', 'esp_cam_live')
        elif self._mode == 'folder':
            if self.folder_idx >= len(self.folder_imgs):
                self._stop()
                self.footer.setText(f'批量推理已完成，共处理 {len(self.folder_imgs)} 张图片')
                return
            path = self.folder_imgs[self.folder_idx]
            self.folder_idx += 1
            self.mode_label.setText(f'批量 {self.folder_idx} / {len(self.folder_imgs)}')
            if self._show_image(path):
                data = self._load(path)
                if data is not None:
                    self._write(data, path.name, 'folder')
            else:
                self._error(f'跳过无法读取的图片：{path.name}')
        elif self._mode == 'loop':
            self._write(self.loop_data, Path(self.image_path).name, 'loop')
        elif self._mode == 'benchmark':
            self._write(self.loop_data, f'基准 #{self.bench_count + 1}', 'benchmark')
        elif self._mode == 'camera' and self._cap:
            import cv2
            ok, frame = self._cap.read()
            if not ok:
                self._error('Mac 摄像头读取失败')
                self._stop()
                return
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.prev.show_image(image)
            self._cam_frame += 1
            p = self.profile
            name = f'Mac摄像头 #{self._cam_frame:04d}'
            self.ilbl.setText(name)
            self.image_info.setText(f'{image.width} × {image.height} → {p["w"]} × {p["h"]}')
            raw = image.resize((p['w'], p['h']), Image.Resampling.BILINEAR).tobytes()
            self._write(bytes((b - 128) & 0xFF for b in raw), name, 'camera')

    def _stop(self):
        was_running = self._mode is not None
        was_stream = self._mode == 'esp_cam_live'
        self._stimer.stop()
        if self._cap:
            self._cap.release()
            self._cap = None
        self._mode = None
        if was_stream and self.conn and self.sp:
            try:
                self.sp.write(CMD_ESP_STREAM_OFF)
                self.sp.flush()
            except (SerialException, OSError):
                pass
        if was_running:
            self._log('连续推理已停止' + ('，等待当前帧返回' if self.pending else ''))
        self._sync_controls()

    def _export(self):
        if not self.history:
            return
        default = Path.home() / f'MCUNet_结果_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv'
        path, _ = QFileDialog.getSaveFileName(self, '导出推理记录', str(default), 'CSV (*.csv)')
        if not path:
            return
        if not Path(path).suffix:
            path += '.csv'
        try:
            with open(path, 'w', newline='', encoding='utf-8-sig') as output:
                writer = csv.writer(output)
                writer.writerow(CSV_FIELDS)
                writer.writerows(self.history)
            self._log(f'已导出 {len(self.history)} 条记录：{path}')
            self.footer.setText(f'已导出 {len(self.history)} 条记录至 {Path(path).name}')
        except OSError as exc:
            QMessageBox.warning(self, '导出失败', str(exc))

    def _toggle_record(self):
        if self.recording:
            self._stop_record()
            return
        default = Path.home() / f'MCUNet_实时记录_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv'
        path, _ = QFileDialog.getSaveFileName(self, '实时记录到 CSV', str(default), 'CSV (*.csv)')
        if not path:
            return
        if not Path(path).suffix:
            path += '.csv'
        try:
            self.rec_file = open(path, 'w', newline='', encoding='utf-8-sig')
            self.rec_writer = csv.writer(self.rec_file)
            self.rec_writer.writerow(CSV_FIELDS)
            self.rec_file.flush()
            self.recording = True
            self.recbtn.setText('● 停止记录')
            self.recpath_lbl.setText(f'正在实时写入：{path}')
            self._log(f'已开启实时记录：{path}')
        except OSError as exc:
            self._stop_record()
            QMessageBox.warning(self, '记录失败', str(exc))

    def _stop_record(self):
        if self.rec_file:
            self.rec_file.close()
        self.rec_file = self.rec_writer = None
        self.recording = False
        self.recbtn.setText('实时记录…')
        self.recpath_lbl.setText('可导出本次会话的推理结果（支持 VWW 与 ImageNet IN2）。')

    def _clear_view(self):
        if self.tabs.currentIndex() == 1:
            self.log.clear()
            return
        if self.pending or self._mode:
            self.footer.setText('请先停止推理并等待当前结果，再清空历史。')
            return
        self.history.clear()
        self.table.setRowCount(0)
        self.stats = {'done': 0, 'person': 0, 'no_person': 0, 'err': 0, 'infer_sum': 0}
        self._update_stats()
        self.tabs.setTabText(0, '结果历史  0')
        self._set_waiting_ui('等待下一帧', '本次会话统计已清空')
        for label, bar in zip(self.score_labels, self.score_bars):
            label.setText('—')
            bar.setValue(0)
        for i in range(5):
            self.in2_name_labels[i].setText(f'Top-{i + 1}  —')
            self.in2_score_labels[i].setText('—')
            self.in2_bars[i].setValue(0)
        self._sync_controls()

    def _log(self, message, err=False):
        self.log.moveCursor(QTextCursor.End)
        self.log.setTextColor(QColor('#bf5c65' if err else '#607888'))
        self.log.insertPlainText(f'{datetime.datetime.now():%H:%M:%S}  {message}\n')
        self.log.ensureCursorVisible()

    def closeEvent(self, event):
        self._stop()
        self._rt.stop()
        self._stop_record()
        if self.sp:
            self.sp.close()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('MCUNet Studio')
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
