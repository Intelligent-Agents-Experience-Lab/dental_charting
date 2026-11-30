"""Train or smoke-test the B2 Mask R-CNN structure segmentation baseline."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opg_radchart.datasets import CocoStructureDataset, detection_collate  # noqa: E402
from opg_radchart.models.segmenter import build_maskrcnn  # noqa: E402


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_dataset(config: dict, split: str) -> CocoStructureDataset:
    data = config["data"]
    root = ROOT / data["root"]
    key = "train_annotations" if split == "train" else "validation_annotations"
    return CocoStructureDataset(root / data[key], root, data["categories"], data.get("max_side"))


def smoke_test(config: dict) -> None:
    for split in ("train", "validation"):
        dataset = build_dataset(config, split)
        image, target = dataset[0]
        assert image.ndim == 3 and image.shape[0] == 3
        assert target["boxes"].shape[0] == target["labels"].shape[0] == target["masks"].shape[0]
        assert target["boxes"].shape[0] > 0
        print(f"{split}: {len(dataset)} supervised images; sample={tuple(image.shape)}; instances={len(target['labels'])}")
    print("Segmentation data smoke test passed.")


def train(
    config: dict,
    epochs: int | None = None,
    batch_size: int | None = None,
    resume: Path | None = None,
) -> None:
    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(config, "train")
    settings = config["training"]
    loader = DataLoader(
        dataset,
        batch_size=batch_size or int(settings["batch_size"]),
        shuffle=True,
        num_workers=int(settings["workers"]),
        collate_fn=detection_collate,
        pin_memory=device.type == "cuda",
    )
    model = build_maskrcnn(len(dataset.class_names), bool(config["model"]["pretrained"])).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=bool(settings["amp"]) and device.type == "cuda")
    checkpoint_dir = ROOT / settings["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    if resume is not None:
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"])
        print(f"resumed={resume} completed_epoch={start_epoch}")
    epoch_count = epochs or int(settings["epochs"])
    if start_epoch >= epoch_count:
        raise ValueError(f"Checkpoint is already at epoch {start_epoch}; requested total is {epoch_count}")
    for epoch in range(start_epoch, epoch_count):
        model.train()
        running_loss = 0.0
        for images, targets in loader:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                losses = model(images, targets)
                loss = sum(losses.values())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach())
        checkpoint = checkpoint_dir / f"epoch_{epoch + 1:03d}.pt"
        torch.save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "class_names": dataset.class_names, "config": config}, checkpoint)
        print(f"epoch={epoch + 1} mean_loss={running_loss / max(len(loader), 1):.6f} checkpoint={checkpoint}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/segmentation/maskrcnn_r50_baseline.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--epochs", type=int, help="Override the configured epoch count for this run")
    parser.add_argument("--batch-size", type=int, help="Override batch size for this run")
    parser.add_argument("--resume", type=Path, help="Resume model and optimizer state from a checkpoint")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.smoke_test:
        smoke_test(config)
    else:
        train(config, epochs=args.epochs, batch_size=args.batch_size, resume=args.resume)


if __name__ == "__main__":
    main()
