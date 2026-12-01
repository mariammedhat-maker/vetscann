"""Inference + Grad-CAM. Works with all 5 models in train_compare.py.
Usage:  from infer import Predictor ; p = Predictor() ; out = p.predict(PIL_image)
"""
import io, json, base64, os
import numpy as np, torch, torch.nn as nn
from PIL import Image
from torchvision import models as tvm, transforms as T

SIZE = 224
dev = "cuda" if torch.cuda.is_available() else "cpu"
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf = T.Compose([T.Grayscale(3), T.Resize((SIZE, SIZE)), T.ToTensor(), norm])

def build(name):
    if name == "densenet121":
        m = tvm.densenet121(); m.classifier = nn.Linear(m.classifier.in_features, 2); layer = m.features.denseblock4
    elif name == "resnet50":
        m = tvm.resnet50(); m.fc = nn.Linear(m.fc.in_features, 2); layer = m.layer4[-1]
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(); m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2); layer = m.features[-1]
    elif name == "convnext_tiny":
        m = tvm.convnext_tiny(); m.classifier[2] = nn.Linear(m.classifier[2].in_features, 2); layer = m.features[-1]
    elif name == "swin_t":
        m = tvm.swin_t(); m.head = nn.Linear(m.head.in_features, 2); layer = m.features[-1]
    else:
        raise ValueError(name)
    return m, layer

class Predictor:
    def __init__(self, model_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"), name=None):
        if name is None:                                  # best.json if usable, else any .pt found in models/
            try:
                name = json.load(open(os.path.join(model_dir, "best.json")))["name"]
                if not os.path.exists(os.path.join(model_dir, f"{name}.pt")): name = None
            except Exception:
                name = None
            if name is None:
                pts = sorted(f[:-3] for f in os.listdir(model_dir) if f.endswith(".pt"))
                if not pts: raise FileNotFoundError("No .pt model file found in the models folder")
                name = pts[0]
        self.name = name
        self.model, self.layer = build(name)
        self.model.load_state_dict(torch.load(os.path.join(model_dir, f"{name}.pt"), map_location=dev))
        for mod in self.model.modules():                 # in-place activations break gradient hooks
            if hasattr(mod, "inplace"): mod.inplace = False
        self.model.to(dev).eval()
        self.channels_last = (name == "swin_t")      # Swin feature maps are B,H,W,C
        self._a = self._g = None
        def fwd(m, i, o):
            self._a = o
            if o.requires_grad: o.register_hook(lambda g: setattr(self, "_g", g))
        self.layer.register_forward_hook(fwd)

    def _cam(self, x, cls):
        self.model.zero_grad()
        x = x.clone().requires_grad_(True)
        logits = self.model(x); logits[0, cls].backward()
        a, g = self._a.detach(), self._g.detach()
        if self.channels_last: a, g = a.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
        w = g.mean((2, 3), keepdim=True)
        cam = torch.relu((w * a).sum(1))[0].cpu().numpy()
        cam -= cam.min(); cam /= (cam.max() + 1e-8)
        return cam, torch.softmax(logits.detach(), 1)[0].cpu().numpy()

    def predict(self, img: Image.Image, threshold=0.5):
        img = img.convert("RGB")
        x = tf(img).unsqueeze(0).to(dev)
        cam, probs = self._cam(x, 1)                      # CAM for the "fracture" class
        p_frac = float(probs[1]); is_f = p_frac >= threshold
        conf = p_frac if is_f else 1 - p_frac
        # heatmap overlay (blue->red) on the original image
        heat = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BICUBIC)) / 255.0
        rgb = np.stack([heat, np.clip(1 - np.abs(heat - 0.5) * 2, 0, 1), 1 - heat], -1)
        base = np.array(img.convert("L").convert("RGB")) / 255.0
        over = (0.55 * base + 0.45 * rgb * (heat[..., None] > 0.15)) + 0.0
        over = np.clip(np.where(heat[..., None] > 0.15, over, base), 0, 1)
        buf = io.BytesIO(); Image.fromarray((over * 255).astype(np.uint8)).save(buf, "JPEG", quality=88)
        # marker = peak of the CAM, in % of image size (what vet.html expects)
        iy, ix = np.unravel_index(cam.argmax(), cam.shape)
        marker = {"x": round(100 * (ix + .5) / cam.shape[1], 1), "y": round(100 * (iy + .5) / cam.shape[0], 1), "w": 14}
        return {"label": "Fracture" if is_f else "Normal", "confidence": round(100 * conf),
                "p_fracture": round(p_frac, 4), "marker": marker, "model": self.name,
                "heatmap": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}
