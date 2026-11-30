"""OpenCV ile MobileNetV2 ve HOG özellikleri."""

import cv2
import numpy as np


def normalized_rows(values):
    values = np.asarray(values, np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


class MobileNetFeatures:
    def __init__(self, model_path, side=160):
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(model_path, np.uint8))
        self.side = side

    def prepare(self, image):
        height, width = image.shape[:2]
        scale = self.side / max(height, width)
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        left, top = (self.side-width)//2, (self.side-height)//2
        return cv2.copyMakeBorder(resized, top, self.side-height-top, left, self.side-width-left, cv2.BORDER_REPLICATE)

    def __call__(self, images):
        prepared = [self.prepare(image) for image in images]
        blob = cv2.dnn.blobFromImages(prepared, 1 / 255, (self.side, self.side), swapRB=True)
        blob -= np.array([.485, .456, .406], np.float32)[None, :, None, None]
        blob /= np.array([.229, .224, .225], np.float32)[None, :, None, None]
        self.net.setInput(blob)
        return normalized_rows(self.net.forward().reshape(len(prepared), -1))


def combine_features(deep, hog, hog_weight):
    return np.ascontiguousarray(np.hstack((deep, hog_weight * hog)), dtype=np.float32)
