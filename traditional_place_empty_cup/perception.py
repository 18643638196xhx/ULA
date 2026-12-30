"""Grounded (GroundingDINO + SAM2) perception base class, reconstructed.

The original implementation shipped outside the ULA repo together with a
~2.2 GB third_party/ directory. This version keeps the constructor surface and
the DINO plumbing ULA subclasses rely on (_run_dino returning tensors,
_xyxy(box, w, h)), loading models lazily.
"""
from __future__ import annotations

import numpy as np


class GroundedFoundationPerception:
    def __init__(
        self,
        dino_config=None,
        dino_checkpoint=None,
        dino_text_encoder=None,
        sam2_checkpoint=None,
        foundationpose_root=None,
        groundingdino_root=None,
        sam2_root=None,
        device="cuda",
        box_threshold=0.30,
        text_threshold=0.25,
        **kwargs,
    ):
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.dino_config = dino_config
        self.dino_checkpoint = dino_checkpoint
        self.dino_text_encoder = dino_text_encoder
        self.sam2_checkpoint = sam2_checkpoint
        self.foundationpose_root = foundationpose_root
        self.groundingdino_root = groundingdino_root
        self.sam2_root = sam2_root
        self.extra_kwargs = kwargs
        self.torch = None
        self.dino = None
        self.sam = None
        self.predict_dino = None
        self.dino_transform = None
        self.__dict__["_models_ready"] = False

    # -- lazy model loading -------------------------------------------------
    def _ensure_models(self):
        if self.__dict__.get("_models_ready"):
            return
        import torch
        from groundingdino.datasets import transforms
        from groundingdino.models import build_model
        from groundingdino.util.inference import predict
        from groundingdino.util.misc import clean_state_dict
        from groundingdino.util.slconfig import SLConfig
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        self.predict_dino = predict
        config = SLConfig.fromfile(str(self.dino_config))
        config.device = str(self.device)
        if self.dino_text_encoder:
            config.text_encoder_type = str(self.dino_text_encoder)
        self.dino = build_model(config)
        weights = torch.load(self.dino_checkpoint, map_location="cpu", weights_only=False)
        self.dino.load_state_dict(clean_state_dict(weights["model"]), strict=False)
        self.dino.to(self.device).eval()
        self.dino_transform = transforms.Compose([
            transforms.RandomResize([800], max_size=1333),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.sam = SAM2ImagePredictor(build_sam2(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(self.sam2_checkpoint), device=str(self.device),
            apply_postprocessing=False,
        ))
        self.__dict__["_models_ready"] = True

    # -- helpers ULA subclasses reuse --------------------------------------
    def _xyxy(self, box, w=None, h=None):
        """Normalised cxcywh box -> pixel xyxy."""
        if isinstance(w, (tuple, list)) and len(w) == 2:
            w, h = w
        b = np.asarray(box).reshape(-1).astype(float)
        if b.size != 4:
            raise ValueError(f"expected 4-length box, got {b.size}")
        cx, cy, bw, bh = b
        x0, y0 = cx - bw / 2.0, cy - bh / 2.0
        x1, y1 = cx + bw / 2.0, cy + bh / 2.0
        if w is not None:
            x0, x1 = x0 * float(w), x1 * float(w)
            y0, y1 = y0 * float(h), y1 * float(h)
        return np.array([x0, y0, x1, y1], dtype=float)

    def _run_dino(self, rgb, caption, box_threshold=None, text_threshold=None):
        """Return (boxes_norm_cxcywh_tensor, scores_tensor, phrases)."""
        if self.__dict__.get("dino") is None:
            self._ensure_models()
        from PIL import Image
        image = self.dino_transform(Image.fromarray(np.asarray(rgb, dtype=np.uint8)), None)[0]
        boxes, logits, phrases = self.predict_dino(
            model=self.dino,
            image=image,
            caption=caption,
            box_threshold=self.box_threshold if box_threshold is None else box_threshold,
            text_threshold=self.text_threshold if text_threshold is None else text_threshold,
            device=str(self.device),
        )
        return boxes, logits.reshape(-1), list(phrases)
