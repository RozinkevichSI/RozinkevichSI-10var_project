import multiprocessing
import torch
import torchvision
from torchvision.models.detection.retinanet import RetinaNetHead
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torch.amp import GradScaler
from torch_fast import train_loader
from train_utils import train_one_epoch
from tqdm import tqdm

if __name__ == '__main__':
    multiprocessing.freeze_support()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = torch.device('cpu')
    import gc
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    model = torchvision.models.detection.retinanet_resnet50_fpn(pretrained=True)
    for name, param in model.backbone.named_parameters():
        if 'layer4' not in name and 'fpn' not in name:
            param.requires_grad = False

    num_classes = 2
    num_anchors = model.head.classification_head.num_anchors
    in_channels = model.backbone.out_channels
    model.head = RetinaNetHead(in_channels, num_anchors, num_classes)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = SGD(params, lr=0.01, momentum=0.9, weight_decay=0.0005)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

    use_amp = True if device.type == 'cuda' else False
    scaler = GradScaler(device.type) if use_amp else None

    NUM_EPOCHS = 30
    for epoch in range(NUM_EPOCHS):
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", unit="batch")
        loss = train_one_epoch(model, optimizer, progress_bar, device, scaler, fp16=use_amp)
        scheduler.step()
        print(f"RetinaNet epoch {epoch+1}, loss={loss:.4f}")

    torch.save(model.state_dict(), 'retinanet_sku.pth')