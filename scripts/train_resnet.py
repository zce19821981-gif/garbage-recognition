from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from garbage_recognition.utils import default_device, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练生活垃圾 ResNet 分类模型。")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "datasets" / "garbage_cls")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet34", "resnet50"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default=default_device())
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs" / "classify")
    parser.add_argument("--name", type=str, default="resnet18_garbage")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def load_dependencies():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
        from torchvision import datasets, models, transforms
    except ImportError as exc:
        raise SystemExit("缺少 torch/torchvision，请先执行 `pip install -r requirements.txt`。") from exc
    return torch, nn, DataLoader, datasets, models, transforms


def build_model(models, nn, model_name: str, num_classes: int, pretrained: bool):
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
    elif model_name == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        model = models.resnet34(weights=weights)
    else:
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def accuracy_from_logits(torch, logits, labels) -> float:
    preds = torch.argmax(logits, dim=1)
    return float((preds == labels).sum().item()), float(labels.size(0))


def run_epoch(torch, model, loader, criterion, optimizer, device: str, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    loss_sum = 0.0
    correct = 0.0
    total = 0.0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                loss.backward()
                optimizer.step()

            batch_correct, batch_total = accuracy_from_logits(torch, logits, labels)
            loss_sum += float(loss.item()) * batch_total
            correct += batch_correct
            total += batch_total

    avg_loss = loss_sum / max(total, 1.0)
    avg_acc = correct / max(total, 1.0)
    return avg_loss, avg_acc


def main() -> None:
    args = parse_args()
    torch, nn, DataLoader, datasets, models, transforms = load_dependencies()

    train_dir = args.data_root / "train"
    val_dir = args.data_root / "val"
    test_dir = args.data_root / "test"
    if not train_dir.exists() or not val_dir.exists() or not test_dir.exists():
        raise SystemExit("分类数据集不存在，请先执行 `python3 scripts/prepare_classification_dataset.py`。")

    train_tf = transforms.Compose(
        [
            transforms.Resize((args.img_size + 32, args.img_size + 32)),
            transforms.RandomResizedCrop(args.img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((args.img_size + 32, args.img_size + 32)),
            transforms.CenterCrop(args.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(str(val_dir), transform=eval_tf)
    test_ds = datasets.ImageFolder(str(test_dir), transform=eval_tf)

    num_classes = len(train_ds.classes)
    model = build_model(models, nn, args.model, num_classes, pretrained=not args.no_pretrained)
    model = model.to(args.device)

    train_targets = [train_ds.classes[index] for index in train_ds.targets]
    class_counts = Counter(train_targets)
    class_weights = [len(train_targets) / max(class_counts[name], 1) for name in train_ds.classes]
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=args.device)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )

    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    run_dir = args.project / args.name
    ensure_dir(run_dir)
    weights_dir = run_dir / "weights"
    ensure_dir(weights_dir)

    best_val_acc = -1.0
    best_epoch = -1
    history: list[dict[str, float | int]] = []
    stale_epochs = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(torch, model, train_loader, criterion, optimizer, args.device, train=True)
        val_loss, val_acc = run_epoch(torch, model, val_loader, criterion, optimizer, args.device, train=False)
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
            }
        )
        print(
            f"epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_name": args.model,
            "class_names": train_ds.classes,
            "img_size": args.img_size,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        torch.save(checkpoint, weights_dir / "last.pt")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            stale_epochs = 0
            torch.save(checkpoint, weights_dir / "best.pt")
        else:
            stale_epochs += 1

        if stale_epochs >= args.patience:
            print(f"触发早停，连续 {args.patience} 轮验证集未提升。")
            break

    best_checkpoint = torch.load(weights_dir / "best.pt", map_location=args.device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_loss, test_acc = run_epoch(torch, model, test_loader, criterion, optimizer, args.device, train=False)

    summary = {
        "data_root": str(args.data_root),
        "run_dir": str(run_dir),
        "model": args.model,
        "device": args.device,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 6),
        "test_loss": round(test_loss, 6),
        "test_acc": round(test_acc, 6),
        "class_names": train_ds.classes,
        "class_counts": dict(class_counts),
        "seconds": round(time.time() - start_time, 2),
        "history": history,
    }

    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nResNet 分类训练完成。")
    print(f"最佳验证准确率: {best_val_acc:.4f} @ epoch {best_epoch}")
    print(f"测试集准确率: {test_acc:.4f}")
    print(f"结果目录: {run_dir}")


if __name__ == "__main__":
    main()
