import numpy as np, cv2, torch, segmentation_models_pytorch as smp

CLASSES = ['meningioma', 'glioma', 'pituitary']
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 512

def read_gray(file_bytes):
    """uploaded PNG/JPG bytes -> 2D grayscale array"""
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None: raise ValueError('Image read nahi hui')
    if img.ndim == 3: img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    return img

class TumorPredictor:
    def __init__(self, ckpt_path, device=None, thr=0.5, min_area=20, tta=True):
        self.dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        ck = torch.load(ckpt_path, map_location=self.dev)
        cfg = ck['cfg']
        self.model = smp.Unet(cfg['encoder'], encoder_weights=None, in_channels=3, classes=1,
                              aux_params=dict(classes=cfg['n_cls'], dropout=0.3)).to(self.dev)
        self.model.load_state_dict(ck['model']); self.model.eval()
        self.thr, self.min_area, self.tta = thr, min_area, tta

    def _prep(self, gray):
        g = gray.astype(np.float32)
        lo, hi = np.percentile(g, [1, 99])
        g = np.clip((g - lo) / (hi - lo + 1e-6), 0, 1)
        g = cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        x = (np.repeat(g[..., None], 3, 2) - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).float().to(self.dev)

    @torch.no_grad()
    def predict(self, gray):
        H, W = gray.shape[:2]
        x = self._prep(gray)
        seg, cls = self.model(x)
        prob, cprob = seg.sigmoid(), cls.softmax(1)
        if self.tta:                                   # horizontal flip TTA
            seg2, cls2 = self.model(x.flip(-1))
            prob = (prob + seg2.sigmoid().flip(-1)) / 2
            cprob = (cprob + cls2.softmax(1)) / 2
        prob = prob[0, 0].cpu().numpy(); cprob = cprob[0].cpu().numpy()
        mask = (prob > self.thr).astype(np.uint8)

        sx, sy = W / SIZE, H / SIZE
        circles = []
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.min_area: continue
            (cx, cy), r = cv2.minEnclosingCircle(c)
            region = np.zeros_like(mask); cv2.drawContours(region, [c], -1, 1, -1)
            circles.append(dict(x=float(cx * sx), y=float(cy * sy), r=float(r * (sx + sy) / 2),
                                area_px=float(area), confidence=float(prob[region > 0].mean())))

        # overlay (original size)
        g8 = gray if gray.dtype == np.uint8 else cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        overlay = cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR)
        for c in circles:
            cv2.circle(overlay, (int(c['x']), int(c['y'])), int(c['r'] + 8), (0, 0, 255), 2)
        k = int(cprob.argmax())
        return dict(tumor_found=len(circles) > 0, tumor_type=CLASSES[k], type_confidence=float(cprob[k]),
                    type_probs={n: float(p) for n, p in zip(CLASSES, cprob)},
                    circles=circles, overlay=overlay,
                    mask=cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST) * 255)
