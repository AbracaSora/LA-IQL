"""训练过程日志：按 step / epoch 记录指标，保存为 BC/IQL+时间戳.log。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

LOG_DIR = Path("logs")


class TrainLogger:
    def __init__(self, prefix: str) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = LOG_DIR / f"{prefix}{timestamp}.log"
        self._write(f"=== {prefix} Training Log ===")
        self._write(f"Started at {datetime.now().isoformat()}")

    def _write(self, msg: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(f"{ts} | {msg}\n")

    def info(self, msg: str) -> None:
        self._write(f"INFO | {msg}")

    def log_step(
        self,
        *,
        phase: str,
        epoch: int,
        step: int,
        total_steps: int,
        loss: float,
        acc: float,
        extra: str = "",
    ) -> None:
        suffix = f" | {extra}" if extra else ""
        self._write(
            f"STEP | phase={phase} epoch={epoch} step={step}/{total_steps} "
            f"loss={loss:.6f} acc={acc:.4%}{suffix}"
        )

    def log_epoch(
        self,
        *,
        epoch: int,
        total_epochs: int,
        train_loss: float,
        train_acc: float,
        val_loss: float | None = None,
        val_acc: float | None = None,
        extra: str = "",
    ) -> None:
        msg = (
            f"EPOCH | epoch={epoch}/{total_epochs} "
            f"train_loss={train_loss:.6f} train_acc={train_acc:.4%}"
        )
        if val_loss is not None and val_acc is not None:
            msg += f" val_loss={val_loss:.6f} val_acc={val_acc:.4%}"
        if extra:
            msg += f" | {extra}"
        self._write(msg)

    def log_final(
        self,
        *,
        train_loss: float,
        train_acc: float,
        val_loss: float | None = None,
        val_acc: float | None = None,
        extra: str = "",
    ) -> None:
        msg = (
            f"FINAL | train_loss={train_loss:.6f} train_acc={train_acc:.4%}"
        )
        if val_loss is not None and val_acc is not None:
            msg += f" val_loss={val_loss:.6f} val_acc={val_acc:.4%}"
        if extra:
            msg += f" | {extra}"
        self._write(msg)
        self._write(f"Finished at {datetime.now().isoformat()}")
