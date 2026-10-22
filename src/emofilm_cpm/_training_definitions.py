"""Definitions extracted without changing their bodies; see provenance/sources.json."""
import contextlib
import time
import torch

def autocast(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext()


def fit(model, criterion, train_dl, val_dl, cfg, device, benchmark_steps=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=.5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, best_state, waiting, steps = float("inf"), None, 0, 0
    history = []
    started = time.monotonic()
    for epoch in range(cfg["epochs"]):
        model.train()
        for x, y, _ in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                loss = criterion(model(x), y)["total"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            steps += 1
            if benchmark_steps and steps >= benchmark_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                return None, {"training_steps": steps, "seconds": time.monotonic()-started}
        model.eval()
        total, n = 0., 0
        with torch.no_grad():
            for x, y, _ in val_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with autocast(device):
                    loss = criterion(model(x), y)["total"]
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite validation loss")
                total += float(loss)*len(x)
                n += len(x)
        value = total/n
        history.append({"epoch": epoch+1, "val_loss": value})
        scheduler.step(value)
        if value < best:
            best, waiting = value, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waiting += 1
            if waiting >= cfg["patience"]:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return best_state, {"training_steps": steps, "seconds": time.monotonic()-started, "history": history}
