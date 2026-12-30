"""Lightweight persistent GroundingDINO worker (runs in worldla env, zero SAM2 overhead)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_WORLDLA_PYTHON = Path("/root/autodl-tmp/envs/worldla/bin/python")


def _install_shims_if_needed() -> None:
    """Provide minimal pure-PyTorch shims for torchvision/timm when running in worldla env."""
    import importlib.machinery
    import types
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers  # noqa: F401  # import before shims so find_spec checks run cleanly

    if "torchvision" not in sys.modules:
        try:
            import torchvision  # noqa: F401
        except ImportError:
            tv = types.ModuleType("torchvision")
            tv.__version__ = "0.20.0"
            tv._is_tracing = lambda: False

            tv_ops = types.ModuleType("torchvision.ops")
            tv_ops_boxes = types.ModuleType("torchvision.ops.boxes")
            tv_ops_misc = types.ModuleType("torchvision.ops.misc")
            tv_models = types.ModuleType("torchvision.models")
            tv_models_utils = types.ModuleType("torchvision.models._utils")

            def _box_area(boxes: torch.Tensor) -> torch.Tensor:
                return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)

            def _nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
                if boxes.numel() == 0:
                    return torch.empty((0,), dtype=torch.int64, device=boxes.device)
                order = scores.argsort(descending=True)
                keep = []
                areas = _box_area(boxes)
                while order.numel() > 0:
                    i = int(order[0].item())
                    keep.append(i)
                    if order.numel() == 1:
                        break
                    rest = order[1:]
                    xx1 = torch.maximum(boxes[i, 0], boxes[rest, 0])
                    yy1 = torch.maximum(boxes[i, 1], boxes[rest, 1])
                    xx2 = torch.minimum(boxes[i, 2], boxes[rest, 2])
                    yy2 = torch.minimum(boxes[i, 3], boxes[rest, 3])
                    inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
                    iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
                    order = rest[iou <= iou_threshold]
                return torch.tensor(keep, dtype=torch.int64, device=boxes.device)

            def _box_convert(boxes: torch.Tensor, in_fmt: str, out_fmt: str) -> torch.Tensor:
                if in_fmt == out_fmt:
                    return boxes.clone()
                if in_fmt == "cxcywh" and out_fmt == "xyxy":
                    cx, cy, w, h = boxes.unbind(-1)
                    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)
                if in_fmt == "xyxy" and out_fmt == "cxcywh":
                    x1, y1, x2, y2 = boxes.unbind(-1)
                    return torch.stack([0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1], dim=-1)
                raise NotImplementedError(f"box_convert {in_fmt} -> {out_fmt}")

            tv_ops_boxes.nms = _nms
            tv_ops_boxes.box_area = _box_area
            tv_ops.boxes = tv_ops_boxes
            tv_ops.box_convert = _box_convert
            tv_ops_misc.interpolate = F.interpolate
            tv_ops.misc = tv_ops_misc
            tv_models_utils.IntermediateLayerGetter = nn.Module
            tv_models._utils = tv_models_utils
            tv.ops = tv_ops
            tv.models = tv_models

            for name, mod in [
                ("torchvision", tv),
                ("torchvision.ops", tv_ops),
                ("torchvision.ops.boxes", tv_ops_boxes),
                ("torchvision.ops.misc", tv_ops_misc),
                ("torchvision.models", tv_models),
                ("torchvision.models._utils", tv_models_utils),
            ]:
                mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
                sys.modules[name] = mod

    if "timm" not in sys.modules:
        try:
            import timm  # noqa: F401
        except ImportError:
            timm_mod = types.ModuleType("timm")
            timm_models = types.ModuleType("timm.models")
            timm_layers = types.ModuleType("timm.models.layers")

            class _DropPath(nn.Module):
                def __init__(self, drop_prob: float = 0.0, **kwargs: Any):
                    super().__init__()
                    self.drop_prob = drop_prob

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return x

            def _to_2tuple(x: Any) -> tuple[Any, Any]:
                return (x, x) if not isinstance(x, (tuple, list)) else tuple(x)

            def _trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0):
                return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)

            timm_layers.DropPath = _DropPath
            timm_layers.to_2tuple = _to_2tuple
            timm_layers.trunc_normal_ = _trunc_normal_
            timm_models.layers = timm_layers
            timm_mod.models = timm_models
            for name, mod in [
                ("timm", timm_mod),
                ("timm.models", timm_models),
                ("timm.models.layers", timm_layers),
            ]:
                mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
                sys.modules[name] = mod

    if "addict" not in sys.modules:
        try:
            import addict  # noqa: F401
        except ImportError:
            addict_mod = types.ModuleType("addict")

            class _AttrDict(dict):
                def __getattr__(self, k: str) -> Any:
                    try:
                        return self[k]
                    except KeyError as e:
                        raise AttributeError(k) from e

                def __setattr__(self, k: str, v: Any) -> None:
                    self[k] = v

            addict_mod.Dict = _AttrDict
            addict_mod.__spec__ = importlib.machinery.ModuleSpec("addict", None)
            sys.modules["addict"] = addict_mod

    if "yapf" not in sys.modules:
        try:
            import yapf  # noqa: F401
        except ImportError:
            yapf_mod = types.ModuleType("yapf")
            yapf_lib = types.ModuleType("yapf.yapflib")
            yapf_api = types.ModuleType("yapf.yapflib.yapf_api")
            yapf_api.FormatCode = lambda text, **kwargs: (text, False)
            yapf_lib.yapf_api = yapf_api
            yapf_mod.yapflib = yapf_lib
            for name, mod in [
                ("yapf", yapf_mod),
                ("yapf.yapflib", yapf_lib),
                ("yapf.yapflib.yapf_api", yapf_api),
            ]:
                mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
                sys.modules[name] = mod

    if "supervision" not in sys.modules:
        try:
            import supervision  # noqa: F401
        except ImportError:
            sv_mod = types.ModuleType("supervision")
            sv_mod.Detections = object
            sv_mod.__spec__ = importlib.machinery.ModuleSpec("supervision", None)
            sys.modules["supervision"] = sv_mod

    # Stub visualizer and datasets.transforms (unused at inference)
    for stub_name, attrs in [
        ("groundingdino.util.visualizer", {"COCOVisualizer": object}),
        ("groundingdino.datasets", {}),
        ("groundingdino.datasets.transforms", {}),
    ]:
        if stub_name not in sys.modules:
            m = types.ModuleType(stub_name)
            for k, v in attrs.items():
                setattr(m, k, v)
            m.__spec__ = importlib.machinery.ModuleSpec(stub_name, None)
            sys.modules[stub_name] = m
    sys.modules["groundingdino.datasets"].transforms = sys.modules["groundingdino.datasets.transforms"]

    if "cv2" not in sys.modules:
        try:
            import cv2  # noqa: F401
        except ImportError:
            cv2_mod = types.ModuleType("cv2")
            cv2_mod.__spec__ = importlib.machinery.ModuleSpec("cv2", None)
            sys.modules["cv2"] = cv2_mod


def _preprocess_pil(pil: Image.Image) -> Any:
    import torch

    w, h = pil.size
    scale = min(800.0 / min(w, h), 1333.0 / max(w, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = pil.resize((nw, nh), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()


def _run_server(robotwin_root: Path) -> None:
    dino_root = robotwin_root / "third_party/GroundingDINO"
    sys.path.insert(0, str(dino_root))
    _install_shims_if_needed()

    import torch
    from groundingdino.models import build_model
    from groundingdino.util.inference import predict
    from groundingdino.util.misc import clean_state_dict
    from groundingdino.util.slconfig import SLConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = SLConfig.fromfile(str(dino_root / "groundingdino/config/GroundingDINO_SwinT_OGC.py"))
    config.device = str(device)
    config.text_encoder_type = str(dino_root / "weights/bert-base-uncased")
    model = build_model(config)
    weights = torch.load(
        dino_root / "weights/groundingdino_swint_ogc.pth",
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(clean_state_dict(weights["model"]), strict=False)
    model.to(device).eval()

    sys.stdout.write("GDINO_JSON:" + json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            img_path = req["image"]
            prompts: list[str] = req["prompts"]
            box_thr = float(req.get("box_threshold", 0.15))
            text_thr = float(req.get("text_threshold", 0.12))

            pil = Image.open(img_path).convert("RGB")
            W, H = pil.size
            image_tensor = _preprocess_pil(pil)

            results = []
            with torch.no_grad():
                for prompt in prompts:
                    boxes, logits, phrases = predict(
                        model=model,
                        image=image_tensor,
                        caption=prompt,
                        box_threshold=box_thr,
                        text_threshold=text_thr,
                        device=str(device),
                    )
                    dets = []
                    for box, score, phrase in zip(boxes.cpu().tolist(), logits.cpu().tolist(), phrases):
                        cx, cy, bw, bh = box
                        x0 = max(0.0, (cx - 0.5 * bw) * W)
                        y0 = max(0.0, (cy - 0.5 * bh) * H)
                        x1 = min(float(W), (cx + 0.5 * bw) * W)
                        y1 = min(float(H), (cy + 0.5 * bh) * H)
                        dets.append({
                            "box_xyxy": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                            "score": round(float(score), 4),
                            "phrase": str(phrase),
                        })
                    dets.sort(key=lambda d: d["score"], reverse=True)
                    results.append(dets)
            sys.stdout.write("GDINO_JSON:" + json.dumps({"ok": True, "results": results}) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write("GDINO_JSON:" + json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            sys.stdout.flush()


class GDinoClient:
    """Lazy persistent client to GroundingDINO running in worldla python."""

    def __init__(self, robotwin_root: Path = ROBOTWIN_ROOT, python_bin: Path = DEFAULT_WORLDLA_PYTHON):
        self.robotwin_root = Path(robotwin_root).resolve()
        self.python_bin = Path(python_bin) if Path(python_bin).exists() else Path(sys.executable)
        self._proc: subprocess.Popen[str] | None = None

    def _read_json_line(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"GDinoClient EOF: {err}")
            if line.startswith("GDINO_JSON:"):
                return json.loads(line[len("GDINO_JSON:"):])

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        env.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
        )
        self._proc = subprocess.Popen(
            [str(self.python_bin), str(Path(__file__).resolve()), "--serve", "--robotwin-root", str(self.robotwin_root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        info = self._read_json_line()
        if not info.get("ready"):
            raise RuntimeError(f"GDinoClient unexpected ready message: {info}")

    def detect(
        self,
        rgb: np.ndarray,
        prompts: list[str],
        *,
        box_threshold: float = 0.15,
        text_threshold: float = 0.12,
    ) -> list[list[dict[str, Any]]]:
        self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = tf.name
        try:
            Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(tmp_path)
            req = {
                "image": tmp_path,
                "prompts": list(prompts),
                "box_threshold": float(box_threshold),
                "text_threshold": float(text_threshold),
            }
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            resp = self._read_json_line()
            if not resp.get("ok"):
                raise RuntimeError(f"GDinoClient error: {resp.get('error')}")
            return resp["results"]
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin and self._proc.poll() is None:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--robotwin-root", type=Path, default=ROBOTWIN_ROOT)
    args = ap.parse_args()
    if args.serve:
        _run_server(args.robotwin_root.resolve())
