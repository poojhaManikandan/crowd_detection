import torch
import torchreid
import torchvision.transforms as T
import cv2
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Build OSNet model
model = torchreid.models.build_model(
    name='osnet_x1_0',
    num_classes=1000,
    pretrained=True
)
model.to(device)
model.eval()

# Correct transform: resize to 256x128, normalize with ImageNet stats
transform = T.Compose([
    T.ToPILImage(),
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def extract_features(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Takes a BGR crop from OpenCV (numpy array),
    returns a flat feature embedding (numpy array).
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None

    # Convert BGR to RGB (OSNet expects RGB)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

    # Apply transforms and add batch dimension
    tensor = transform(crop_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model(tensor)
        import torch.nn.functional as F
        features = F.normalize(features, p=2, dim=1)

    # Return as flat numpy array
    return features.cpu().numpy().flatten()