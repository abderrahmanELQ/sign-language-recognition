import cv2
import mediapipe as mp


class HandDetector:

    def __init__(self):

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

    def detect(self, frame):

        original = frame.copy()

        rgb = cv2.cvtColor(
            original,
            cv2.COLOR_BGR2RGB
        )

        results = self.hands.process(rgb)

        if not results.multi_hand_landmarks:
            return None, frame

        hand = results.multi_hand_landmarks[0]

        height, width, _ = original.shape

        # Get hand landmark coordinates
        x_values = [
            landmark.x for landmark in hand.landmark
        ]

        y_values = [
            landmark.y for landmark in hand.landmark
        ]

        x_min = int(min(x_values) * width)
        x_max = int(max(x_values) * width)

        y_min = int(min(y_values) * height)
        y_max = int(max(y_values) * height)

        # --------------------------------------------------
        # Create a larger crop
        # --------------------------------------------------

        hand_width = x_max - x_min
        hand_height = y_max - y_min

        hand_size = max(
            hand_width,
            hand_height
        )

        # Larger than the hand itself.
        # This keeps some background and wrist,
        # similar to the training images.
        crop_size = int(hand_size * 2.0)

        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2

        crop_x1 = center_x - crop_size // 2
        crop_y1 = center_y - crop_size // 2

        crop_x2 = crop_x1 + crop_size
        crop_y2 = crop_y1 + crop_size

        # Keep crop inside the camera image
        crop_x1 = max(0, crop_x1)
        crop_y1 = max(0, crop_y1)

        crop_x2 = min(width, crop_x2)
        crop_y2 = min(height, crop_y2)

        # IMPORTANT:
        # Crop from the original frame BEFORE drawing landmarks.
        hand_image = original[
            crop_y1:crop_y2,
            crop_x1:crop_x2
        ].copy()

        if hand_image.size == 0:
            return None, frame

        # --------------------------------------------------
        # Draw detection only on displayed frame
        # --------------------------------------------------

        cv2.rectangle(
            frame,
            (crop_x1, crop_y1),
            (crop_x2, crop_y2),
            (0, 255, 0),
            2
        )

        self.mp_draw.draw_landmarks(
            frame,
            hand,
            self.mp_hands.HAND_CONNECTIONS
        )

        return hand_image, frame