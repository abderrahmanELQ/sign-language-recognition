import cv2

import torch

from PIL import Image

from PyQt6.QtCore import (
    Qt,
    QTimer
)

from PyQt6.QtGui import (
    QImage,
    QPixmap,
    QFont
)

from PyQt6.QtWidgets import (
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QProgressBar
)

from src.model.cnn import ASLCNN

from src.preprocessing.preprocess import transform

from src.ui.camera import Camera

from src.ui.hand_detector import HandDetector


CLASSES = [
    "A",
    "B",
    "C",
    "D",
    "del",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "nothing",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "space",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z"
]


class MainWindow(QWidget):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "ASL Sign Language Recognition"
        )

        self.resize(
            1200,
            750
        )

        self.camera = Camera()

        self.hand_detector = HandDetector()

        self.timer = QTimer()

        self.timer.timeout.connect(
            self.update_frame
        )

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model = ASLCNN()

        self.model.load_state_dict(
            torch.load(
                "saved_models/asl_model.pth",
                map_location=self.device,
                weights_only=True
            )
        )

        self.model.to(
            self.device
        )

        self.model.eval()

        self.setup_ui()

    def setup_ui(self):

        self.setStyleSheet("""
            QWidget {
                background-color: #121212;
                color: white;
            }

            QLabel {
                color: white;
            }

            QPushButton {
                background-color: #292929;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 25px;
                font-size: 15px;
            }

            QPushButton:hover {
                background-color: #3a3a3a;
            }

            QPushButton:pressed {
                background-color: #444444;
            }

            QFrame {
                background-color: #1e1e1e;
                border-radius: 15px;
            }

            QProgressBar {
                border: none;
                border-radius: 7px;
                background-color: #333333;
                height: 14px;
                text-align: center;
            }

            QProgressBar::chunk {
                border-radius: 7px;
                background-color: #4caf50;
            }
        """)

        title = QLabel(
            "ASL Sign Language Recognition"
        )

        title.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        title.setFont(
            QFont(
                "Arial",
                28,
                QFont.Weight.Bold
            )
        )

        self.camera_label = QLabel(
            "Camera stopped"
        )

        self.camera_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.camera_label.setMinimumSize(
            750,
            550
        )

        self.camera_label.setStyleSheet("""
            background-color: black;
            border-radius: 15px;
        """)

        prediction_frame = QFrame()

        prediction_layout = QVBoxLayout()

        prediction_title = QLabel(
            "Prediction"
        )

        prediction_title.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        prediction_title.setFont(
            QFont(
                "Arial",
                20,
                QFont.Weight.Bold
            )
        )

        self.prediction_label = QLabel(
            "-"
        )

        self.prediction_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.prediction_label.setFont(
            QFont(
                "Arial",
                90,
                QFont.Weight.Bold
            )
        )

        self.confidence_label = QLabel(
            "Confidence: -"
        )

        self.confidence_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.confidence_label.setFont(
            QFont(
                "Arial",
                18
            )
        )

        self.confidence_bar = QProgressBar()

        self.confidence_bar.setRange(
            0,
            100
        )

        self.confidence_bar.setValue(
            0
        )

        self.status_label = QLabel(
            "Camera stopped"
        )

        self.status_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.status_label.setFont(
            QFont(
                "Arial",
                15
            )
        )

        self.device_label = QLabel(
            f"Device: {self.device}"
        )

        self.device_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        prediction_layout.addWidget(
            prediction_title
        )

        prediction_layout.addWidget(
            self.prediction_label
        )

        prediction_layout.addWidget(
            self.confidence_label
        )

        prediction_layout.addWidget(
            self.confidence_bar
        )

        prediction_layout.addSpacing(
            20
        )

        prediction_layout.addWidget(
            self.status_label
        )

        prediction_layout.addSpacing(
            20
        )

        prediction_layout.addWidget(
            self.device_label
        )

        prediction_frame.setLayout(
            prediction_layout
        )

        self.start_button = QPushButton(
            "Start Camera"
        )

        self.start_button.clicked.connect(
            self.start_camera
        )

        self.stop_button = QPushButton(
            "Stop Camera"
        )

        self.stop_button.clicked.connect(
            self.stop_camera
        )

        buttons = QHBoxLayout()

        buttons.addWidget(
            self.start_button
        )

        buttons.addWidget(
            self.stop_button
        )

        left_layout = QVBoxLayout()

        left_layout.addWidget(
            self.camera_label
        )

        left_layout.addLayout(
            buttons
        )

        content = QHBoxLayout()

        content.addLayout(
            left_layout,
            3
        )

        content.addWidget(
            prediction_frame,
            1
        )

        main_layout = QVBoxLayout()

        main_layout.addWidget(
            title
        )

        main_layout.addLayout(
            content
        )

        self.setLayout(
            main_layout
        )

    def start_camera(self):

        if self.camera.is_running():

            return

        success = self.camera.start()

        if not success:

            self.status_label.setText(
                "Could not open camera"
            )

            return

        self.status_label.setText(
            "Camera running"
        )

        self.timer.start(
            30
        )

    def stop_camera(self):

        self.timer.stop()

        self.camera.stop()

        self.camera_label.clear()

        self.camera_label.setText(
            "Camera stopped"
        )

        self.prediction_label.setText(
            "-"
        )

        self.confidence_label.setText(
            "Confidence: -"
        )

        self.confidence_bar.setValue(
            0
        )

        self.status_label.setText(
            "Camera stopped"
        )

    def update_frame(self):

        success, frame = (
            self.camera.read()
        )

        if not success:

            return

        # frame = cv2.flip(
        #     frame,
        #     1
        # )

        hand_image, display_frame = (
            self.hand_detector.detect(
                frame
            )
        )

        if (
            hand_image is not None
            and hand_image.size > 0
        ):

            prediction, confidence = (
                self.predict(
                    hand_image
                )
            )

            self.prediction_label.setText(
                prediction
            )

            self.confidence_label.setText(
                f"Confidence: {confidence:.2f}%"
            )

            self.confidence_bar.setValue(
                int(confidence)
            )

            self.status_label.setText(
                "Hand detected"
            )

        else:

            self.prediction_label.setText(
                "-"
            )

            self.confidence_label.setText(
                "Confidence: -"
            )

            self.confidence_bar.setValue(
                0
            )

            self.status_label.setText(
                "No hand detected"
            )

        self.show_frame(
            display_frame
        )

    def predict(self, frame):

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(
            frame_rgb
        )

        image = transform(
            image
        )

        image = image.unsqueeze(
            0
        )

        image = image.to(
            self.device
        )

        with torch.no_grad():

            outputs = self.model(
                image
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted = (
                torch.max(
                    probabilities,
                    1
                )
            )

        class_name = CLASSES[
            predicted.item()
        ]

        confidence_value = (
            confidence.item() * 100
        )

        return (
            class_name,
            confidence_value
        )

    def show_frame(self, frame):

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        height, width, channels = (
            rgb_frame.shape
        )

        bytes_per_line = (
            channels * width
        )

        image = QImage(
            rgb_frame.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_RGB888
        )

        pixmap = QPixmap.fromImage(
            image
        )

        pixmap = pixmap.scaled(
            self.camera_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.camera_label.setPixmap(
            pixmap
        )

    def closeEvent(self, event):

        self.stop_camera()

        event.accept()