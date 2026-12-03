import cv2


class Camera:

    def __init__(self, camera_index=0):

        self.camera_index = camera_index

        self.capture = None

    def start(self):

        if self.capture is not None:

            return True

        self.capture = cv2.VideoCapture(
            self.camera_index
        )

        if not self.capture.isOpened():

            self.capture.release()

            self.capture = None

            return False

        return True

    def read(self):

        if self.capture is None:

            return False, None

        return self.capture.read()

    def stop(self):

        if self.capture is not None:

            self.capture.release()

            self.capture = None

    def is_running(self):

        return self.capture is not None