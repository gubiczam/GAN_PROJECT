from __future__ import annotations

from pathlib import Path

from PIL import Image
from torchvision import transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _iter_images(root: Path) -> list[Path]:
    files = [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()]
    return sorted(files)


def _center_square_crop(image: Image.Image) -> Image.Image:
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def _load_mtcnn():
    try:
        from facenet_pytorch import MTCNN
    except Exception:
        return None
    return MTCNN(keep_all=True, post_process=False, device="cpu")


def _try_align_mtcnn(image: Image.Image, detector):
    if detector is None:
        return None
    boxes, _ = detector.detect(image)
    if boxes is None or len(boxes) == 0:
        return None

    box = max(boxes, key=lambda b: max(0.0, (b[2] - b[0]) * (b[3] - b[1])))
    x1, y1, x2, y2 = box.tolist()
    width, height = image.size
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    margin_w = 0.2 * bw
    margin_h = 0.25 * bh
    x1 = int(max(0, x1 - margin_w))
    y1 = int(max(0, y1 - margin_h))
    x2 = int(min(width, x2 + margin_w))
    y2 = int(min(height, y2 + margin_h))
    if x2 <= x1 or y2 <= y1:
        return None
    return image.crop((x1, y1, x2, y2))


def prepare_faces_dataset(
    input_root: str,
    output_root: str,
    image_size: int = 64,
    align_faces: bool = True,
    augment_copies: int = 0,
    color_jitter_strength: float = 0.05,
) -> dict[str, int]:
    input_root_path = Path(input_root)
    output_root_path = Path(output_root)
    output_root_path.mkdir(parents=True, exist_ok=True)

    class_dirs = [d for d in sorted(input_root_path.iterdir()) if d.is_dir()]
    if not class_dirs:
        raise ValueError(f"No class directories found in: {input_root_path}")

    base_transform = transforms.Compose([transforms.Resize(image_size), transforms.CenterCrop(image_size)])
    augment_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ColorJitter(
                brightness=color_jitter_strength,
                contrast=color_jitter_strength,
                saturation=color_jitter_strength,
                hue=min(0.02, color_jitter_strength / 2),
            ),
        ]
    )

    total = 0
    aligned = 0
    augmented = 0
    skipped = 0
    mtcnn_used = False
    detector = _load_mtcnn() if align_faces else None

    for class_dir in class_dirs:
        out_class_dir = output_root_path / class_dir.name
        out_class_dir.mkdir(parents=True, exist_ok=True)
        images = _iter_images(class_dir)
        for idx, img_path in enumerate(images):
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception:
                skipped += 1
                continue

            face_crop = None
            if align_faces:
                face_crop = _try_align_mtcnn(img, detector=detector)
                if face_crop is not None:
                    aligned += 1
                    mtcnn_used = True

            if face_crop is None:
                face_crop = _center_square_crop(img)

            out_img = base_transform(face_crop)
            base_name = f"{idx:05d}"
            out_img.save(out_class_dir / f"{base_name}.jpg", quality=95)
            total += 1

            for aug_id in range(augment_copies):
                aug = augment_transform(out_img.copy())
                aug.save(out_class_dir / f"{base_name}_aug{aug_id + 1}.jpg", quality=95)
                total += 1
                augmented += 1

    return {
        "total_saved": total,
        "aligned_faces": aligned,
        "augmented_saved": augmented,
        "skipped": skipped,
        "mtcnn_used": int(mtcnn_used),
    }
