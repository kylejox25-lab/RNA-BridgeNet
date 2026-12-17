import csv
import json

import numpy as np
import pandas as pd
import torch

from dataloader import SCORED, TARGETS, to_device, train_loaders
from model.pretrain import Regressor, load_pretrained


COLUMN_WEIGHTS = [0.30, 0.30, 0.05, 0.30, 0.05]


def weighted_loss(pred, target, weight):
    squared = (pred - target).square()
    mse = (squared * weight).sum((0, 1)) / weight.sum((0, 1)).clamp_min(1e-8)
    return (mse + 1e-8).sqrt() @ pred.new_tensor(COLUMN_WEIGHTS)


def train_epoch(model, loader, optimizer, scaler, args, frozen):
    model.train()
    model.encoder.train(not frozen)
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=args.device)
    samples = 0
    for step, batch in enumerate(loader):
        batch = to_device(batch, args.device)
        with torch.autocast("cuda", enabled=args.amp):
            pred = model(batch)[:, :batch["target"].size(1)]
        loss = weighted_loss(pred.float(), batch["target"], batch["weight"])
        total += loss.detach() * len(pred)
        samples += len(pred)
        # The last accumulation window may contain fewer batches.
        window = min(args.accum, len(loader) - step // args.accum * args.accum)
        scaler.scale(loss / window).backward()
        if (step + 1) % args.accum == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
    return total.item() / samples


def metrics(frame):
    cols = [TARGETS[i] for i in SCORED]
    y = frame[["true_" + c for c in cols]].to_numpy(dtype=float)
    error = (frame[cols].to_numpy() - y) ** 2
    clean = frame.SN_filter.to_numpy(dtype=bool)
    subsets = {"clean": clean, "all": np.ones(len(frame), bool),
               "snr1": frame.signal_to_noise.to_numpy() > 1, "noisy": ~clean}
    result = {}
    for name, mask in subsets.items():
        if mask.any():
            rmse = np.sqrt(np.nanmean(error[mask], axis=0))
            result["val_" + name] = float(rmse.mean())
            if name == "clean":
                result.update({"rmse_" + col: float(v) for col, v in zip(cols, rmse)})
    return result


@torch.inference_mode()
def validate(model, loader, args, fold):
    model.eval()
    predictions = []
    for batch in loader:
        with torch.autocast("cuda", enabled=args.amp):
            output = model(to_device(batch, args.device))
        predictions.append(output[:, :batch["target"].size(1)].float().cpu())
    return validation_frame(loader.dataset.samples, torch.cat(predictions).flatten(0, 1).numpy(), fold)


def validation_frame(samples, values, fold):
    y = torch.stack([s["target"] for s in samples])
    y[torch.stack([s["weight"] for s in samples]) == 0] = torch.nan
    n, length, _ = y.shape
    frame = pd.DataFrame({
        "id": np.repeat([s["id"] for s in samples], length),
        "seqpos": np.tile(np.arange(length), n), "fold": fold,
        "SN_filter": np.repeat([s["clean"] for s in samples], length),
        "signal_to_noise": np.repeat([s["snr"] for s in samples], length),
    })
    frame[TARGETS] = values
    frame[["true_" + c for c in TARGETS]] = y.flatten(0, 1).numpy()
    return frame


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def train_fold(rows, split, fold, config, pretrained, out, args):
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed + fold)
    model = Regressor(**config, pretrained=pretrained).to(args.device)
    cache = args.ernie_dir if model.cached else None
    train, val = train_loaders(rows, split, fold, cache, args, model.relations or ())
    print(f"{out} | train_batches={len(train)} val={len(val.dataset)}", flush=True)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    best = float("inf")
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as file:
        for epoch in range(1, args.epochs + 1):
            frozen = epoch <= args.freeze_epochs
            if epoch == 1 or epoch == args.freeze_epochs + 1:
                model.encoder.requires_grad_(not frozen)
                optimizer = torch.optim.AdamW([
                    {"params": model.encoder.parameters(), "lr": 0.0 if frozen else args.encoder_lr},
                    {"params": [*model.head.parameters(), *model.projection.parameters()],
                     "lr": args.warmup_lr if frozen else args.head_lr},
                ], weight_decay=0.01)
                if not frozen:
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs - args.freeze_epochs)

            loss = train_epoch(model, train, optimizer, scaler, args, frozen)
            oof = validate(model, val, args, fold)
            scores = metrics(oof)
            log = {"epoch": epoch, "loss": loss, "encoder_lr": optimizer.param_groups[0]["lr"],
                   "head_lr": optimizer.param_groups[1]["lr"], **scores}
            if epoch == 1:
                writer = csv.DictWriter(file, fieldnames=list(log))
                writer.writeheader()
            writer.writerow(log)
            file.flush()
            print(" ".join(f"{k}={v:.5g}" for k, v in log.items()), flush=True)
            if not frozen:
                scheduler.step()
            if scores["val_clean"] < best:
                best, best_epoch = scores["val_clean"], epoch
                torch.save({"model": model.state_dict(), "config": config, "ernie_dir": str(cache) if cache else None,
                            "quality": args.quality, "fold": fold, "epoch": epoch}, out / "best.pt")
                save_json(out / "metrics.json", log)
                oof.to_csv(out / "oof.csv", index=False)
            if not frozen and epoch - max(best_epoch, args.freeze_epochs) >= args.patience:
                break
    return pd.read_csv(out / "oof.csv")


def train_models(args, rows, split, folds):
    pretrained = None
    for head, out in args.dirs.items():
        options = args.head_options.get(head, {})
        config = dict(head=head, features=args.features, head_options=options)
        out.mkdir(parents=True, exist_ok=True)
        paths = [out / f"fold_{i}" for i in folds]
        if any(out.glob("fold_*/best.pt")) or (out / "oof.csv").exists():
            if all((p / "best.pt").exists() and (p / "oof.csv").exists() for p in paths) and (out / "oof.csv").exists():
                print(f"Reusing completed {out}")
                continue
            raise FileExistsError(f"Partial experiment at {out}. Use a fresh output directory.")
        if pretrained is None and args.features != "ernie":
            if not args.weight_file.is_file():
                raise FileNotFoundError(args.weight_file)
            pretrained = load_pretrained(args.weight_file)
        save_json(out / "config.json", {**vars(args), **config, "output_dir": str(out)})
        split.to_csv(out / "splits.csv", index=False)
        frames = [train_fold(rows, split, f, config, pretrained, path, args)
                  for f, path in zip(folds, paths)]
        oof = pd.concat(frames, ignore_index=True)
        oof.to_csv(out / "oof.csv", index=False)
        save_json(out / "cv_metrics.json", dict(folds=folds, **metrics(oof)))


if __name__ == "__main__":
    from run import main
    main("train")
