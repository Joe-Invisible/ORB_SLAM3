"""Network-independent person/class mask processing, shared by CLI and callers."""
import cv2
import numpy as np


def exclusion_mask(result, shape, dilation=0):
    if dilation < 0:
        raise ValueError('Dilation must be nonnegative')
    h, w = shape[:2]
    if result.masks is None or len(result.masks.data) == 0:
        return np.zeros((h, w), dtype=np.uint8)
    masks = result.masks.data.detach().cpu().numpy()
    if masks.ndim != 3 or masks.shape[1:] != (h, w):
        raise ValueError('Require retina_masks in original image coordinates; no implicit resize/letterbox mapping')
    mask = np.any(masks > .5, axis=0).astype(np.uint8)*255
    if dilation:
        mask = cv2.dilate(mask, np.ones((2*dilation+1, 2*dilation+1), np.uint8))
    return mask
