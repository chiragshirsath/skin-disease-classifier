import io
from typing import Tuple, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np


SKIN_DISEASES: List[str] = [
    "Actinic Keratosis",
    "Basal Cell Carcinoma",
    "blue naevus",
    "Dermatofibroma",
    "Elastosis Perforans Serpiginosa",
    "lentigo maligna",
    "Melanocytic Nevus",
    "Melanoma",
    "Nevus Sebaceus",
    "Pigmented Benign Keratosis",
    "seborrheic keratosis",
    "squamous cell carcinoma",
    "Vascular Lesion",
]


class CNNArch(nn.Module):
    """A simple CNN as a fallback if a scripted model isn't provided.

    This won't match your training architecture but allows loading a state_dict
    with strict=False, or running a basic model if no weights are compatible.
    """

    def __init__(self, num_classes: int = len(SKIN_DISEASES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class CheckpointModel(nn.Module):
    """Model architecture that exactly matches the checkpoint structure."""
    
    def __init__(self, num_classes: int = len(SKIN_DISEASES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),  # features.0
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),  # features.3
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),  # features.6
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.ModuleList([
            nn.Dropout(0.5),  # classifier.0
            nn.Linear(256 * 18 * 18, 512),  # classifier.1
            nn.BatchNorm1d(512),  # classifier.2
            nn.ReLU(inplace=True),  # classifier.3
            nn.Dropout(0.5),  # classifier.4
            nn.Linear(512, 256),  # classifier.5
            nn.BatchNorm1d(256),  # classifier.6
            nn.ReLU(inplace=True),  # classifier.7
            nn.Dropout(0.5),  # classifier.8
            nn.Linear(256, 128),  # classifier.9
            nn.BatchNorm1d(128),  # classifier.10
            nn.ReLU(inplace=True),  # classifier.11
            nn.Dropout(0.5),  # classifier.12
            nn.Linear(128, 64),  # classifier.13
            nn.BatchNorm1d(64),  # classifier.14
            nn.ReLU(inplace=True),  # classifier.15
            nn.Dropout(0.5),  # classifier.16
            nn.Linear(64, num_classes),  # classifier.17
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (18, 18))
        x = x.view(x.size(0), -1)
        
        for layer in self.classifier:
            x = layer(x)
        
        return x


def _preprocess_image(image: Image.Image, image_size: int = 224) -> torch.Tensor:
    """Convert PIL image to normalized tensor [1, 3, H, W].

    Avoids torchvision dependency; uses simple resize and normalization.
    """
    image = image.convert("RGB")
    image = image.resize((image_size, image_size))
    np_img = np.asarray(image).astype(np.float32) / 255.0  
    tensor = torch.from_numpy(np_img).permute(2, 0, 1)  
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.unsqueeze(0)


def load_model(model_path: str, device: torch.device | str = "cpu") -> nn.Module:
    """Load a trained model.

    Attempt order:
    1) torch.jit.load scripted/trace model
    2) torch.load full model
    3) torch.load state_dict into CNNArch (strict=False)
    """
    device = torch.device(device)

    try:
        scripted = torch.jit.load(model_path, map_location=device)
        scripted.eval()
        try:
            dummy = torch.zeros(1, 3, 224, 224, device=device)
            out = scripted(dummy)
            if out is None:
                raise RuntimeError("JIT model returned None")
            if out.shape[-1] != len(SKIN_DISEASES):
                raise RuntimeError(f"Model output classes ({out.shape[-1]}) != len(SKIN_DISEASES) ({len(SKIN_DISEASES)})")
        except Exception as e:
            raise RuntimeError(f"Loaded JIT model but output shape check failed: {e}")
        return scripted
    except Exception:
        pass

    # 2) Try full model
    try:
        obj = torch.load(model_path, map_location=device)
        if isinstance(obj, nn.Module):
            obj.eval()
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224, device=device)
                out = obj(dummy)
                if out is None or out.shape[-1] != len(SKIN_DISEASES):
                    raise RuntimeError("Loaded full model but output classes don't match SKIN_DISEASES")
            return obj
    except Exception:
        pass

    # 3) Try state_dict with CheckpointModel
    try:
        state = torch.load(model_path, map_location=device)
        if isinstance(state, dict):
            model = CheckpointModel(num_classes=len(SKIN_DISEASES))
            model.to(device)
            model.load_state_dict(state, strict=True)
            model.eval()
            
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224, device=device)
                out = model(dummy)
                if out is None or out.shape[-1] != len(SKIN_DISEASES):
                    raise RuntimeError("CheckpointModel output classes don't match SKIN_DISEASES")
            return model
    except Exception as e:
        print(f"CheckpointModel failed: {e}")

    # 4) Try state_dict into CNNArch fallback
    try:
        model = CNNArch(num_classes=len(SKIN_DISEASES))
        model.to(device)
        state = torch.load(model_path, map_location=device)
        if isinstance(state, dict):
            model.load_state_dict(state, strict=False)
            model.eval()
            
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224, device=device)
                out = model(dummy)
                if out is None or out.shape[-1] != len(SKIN_DISEASES):
                    raise RuntimeError("CNNArch output classes don't match SKIN_DISEASES")
            return model
    except Exception as e:
        print(f"CNNArch fallback failed: {e}")

    # If all else fails
    raise RuntimeError("Failed to load model weights from checkpoint. Check if the model architecture matches the expected format.")


@torch.no_grad()
def predict_skin_disease(image: Image.Image, model: nn.Module, device: torch.device | str) -> Dict[str, object]:
    model_device = next(model.parameters(), torch.tensor([], device=device)).device if isinstance(model, nn.Module) else torch.device(device)
    tensor = _preprocess_image(image).to(model_device)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    best_index = int(np.argmax(probs))
    predicted_class = SKIN_DISEASES[best_index] if 0 <= best_index < len(SKIN_DISEASES) else "Unknown"
    confidence = float(probs[best_index]) if 0 <= best_index < len(SKIN_DISEASES) else 0.0
    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "all_probabilities": probs.tolist(),
    }


