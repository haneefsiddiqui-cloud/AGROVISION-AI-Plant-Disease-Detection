from torch import nn
from torchvision import models, transforms

NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORMALIZE])
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20), transforms.ColorJitter(0.3, 0.3, 0.2),
    transforms.ToTensor(), NORMALIZE])


def build(arch: str, n_classes: int, pretrained: bool = True):
    """Return (model, new_head, blocks_to_unfreeze)."""
    weights = "DEFAULT" if pretrained else None
    if arch == "resnet50":
        m = models.resnet50(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m, m.fc, [m.layer4]
    maker = {"mobilenet_v3": models.mobilenet_v3_large,
             "efficientnet_b0": models.efficientnet_b0}[arch]
    m = maker(weights=weights)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    return m, m.classifier, [m.features[-3:]]
