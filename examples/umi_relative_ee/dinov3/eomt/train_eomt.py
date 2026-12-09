"""Fine-tune the fruit-pretrained DINOv3-B detector on all main v3 images."""

import argparse
from pathlib import Path

from experiment import DATA, SOURCE, network


def fit(root, source=SOURCE, epochs=3, projection=False):
    import lightning.pytorch as pl
    from datasets.posttrain_v2 import PosttrainV2DataModule
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from training.mask_classification_instance import MaskClassificationInstance

    pl.seed_everything(1000, workers=True)
    size = 768
    data = PosttrainV2DataModule(
        path=str(DATA), img_size=(size, size), batch_size=4, num_workers=4, scale_range=(0.65, 1.5)
    )
    data.setup("fit")
    assert len(data.train_dataset) == 115144
    model = MaskClassificationInstance(
        network(source, size),
        (size, size),
        1,
        attn_mask_annealing_enabled=False,
        lr=2e-5,
        llrd_l2_enabled=False,
        warmup_steps=[150, 300],
    )
    if projection:
        from projection import ProjectionLoss

        model.criterion = ProjectionLoss(
            num_points=12544,
            oversample_ratio=3.0,
            importance_sample_ratio=0.75,
            mask_coefficient=5.0,
            dice_coefficient=5.0,
            class_coefficient=2.0,
            num_labels=1,
            no_object_coefficient=0.1,
        )
    ckpt = ModelCheckpoint(
        dirpath=root / "epochs",
        filename="epoch-{epoch:02d}",
        auto_insert_metric_name=False,
        every_n_epochs=1,
        save_top_k=-1,
        save_weights_only=False,
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        max_epochs=epochs,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        gradient_clip_val=0.01,
        enable_progress_bar=False,
        callbacks=[ckpt],
        logger=CSVLogger(str(root), name="training", version=0),
        log_every_n_steps=50,
    )
    model.train()
    completed = sorted((root / "epochs").glob("epoch-*.ckpt"))
    trainer.fit(model, datamodule=data, ckpt_path=str(completed[-1]) if completed else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--projection", action="store_true")
    args = parser.parse_args()
    fit(args.output, args.source, args.epochs, args.projection)
