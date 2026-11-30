"""Classical LSD baseline (DeepLSD/HAWP can replace same contract)."""
def detect(path):
    import cv2
    im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if im is None: raise FileNotFoundError(path)
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(im)[0]
    return [] if lines is None else lines.reshape(-1,4).tolist()
