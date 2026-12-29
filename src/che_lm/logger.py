from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover - tensorboard 为可选依赖
    SummaryWriter = None  # type: ignore[assignment,misc]

SEPARATOR = "-" * 72


def configure_console() -> None:
    """Windows 某些终端/重定向环境默认 cp1252，中文输出会抛 UnicodeEncodeError。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, OSError, ValueError):
                pass


def setup_logging(log_path: Path, logger_name: str = "che_lm.train") -> logging.Logger:
    configure_console()
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


class TrainLogger:
    """统一管理训练日志：控制台/文件日志、metrics.jsonl、config.json 与 TensorBoard。"""

    def __init__(
        self,
        out_dir: Path,
        tb_dir: Path | None = None,
        logger_name: str = "che_lm.train",
    ) -> None:
        configure_console()
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "train.log"
        self.metrics_path = self.out_dir / "metrics.jsonl"
        self.config_path = self.out_dir / "config.json"
        self.tb_dir = Path(tb_dir) if tb_dir is not None else self.out_dir / "tensorboard"
        self.tb_dir.mkdir(parents=True, exist_ok=True)

        self._logger = setup_logging(self.log_path, logger_name=logger_name)
        self._writer: Any = None
        if SummaryWriter is not None:
            self._writer = SummaryWriter(log_dir=str(self.tb_dir))
        else:
            self.warning("未安装 tensorboard，已跳过 TensorBoard 记录")

    def __enter__(self) -> TrainLogger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def info(self, msg: str, *args: Any) -> None:
        self._logger.info(msg, *args)

    def warning(self, msg: str, *args: Any) -> None:
        self._logger.warning(msg, *args)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None
        for handler in self._logger.handlers:
            handler.flush()
            handler.close()
        self._logger.handlers.clear()

    def write_run_config(self, payload: dict[str, Any]) -> None:
        data = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "torch_version": torch.__version__,
            "git_commit": get_git_commit(),
            **payload,
        }
        self.config_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def log_startup(
        self,
        *,
        device: torch.device,
        use_bf16: bool,
        total_params: int,
        trainable_params: int,
        vocab_size: int,
        train_samples: int,
        val_samples: int,
        batch_size: int,
        total_steps: int,
        warmup_steps: int,
    ) -> None:
        self.info(
            "设备: %s (BF16=%s) | 参数量: %.2fM (可训练 %.2fM) | 词表: %d",
            device,
            use_bf16,
            total_params / 1e6,
            trainable_params / 1e6,
            vocab_size,
        )
        self.info(
            "训练语段: %s | 验证语段: %s | Batch: %d | 总步数: %s | Warmup: %s",
            f"{train_samples:,}",
            f"{val_samples:,}",
            batch_size,
            f"{total_steps:,}",
            f"{warmup_steps:,}",
        )
        self.info("输出目录: %s | 日志: %s", self.out_dir, self.log_path)
        self.info(SEPARATOR)

    def log_resume_info(
        self,
        resume_path: Path,
        *,
        last_epoch: int,
        global_step: int,
        best_sent_acc: float,
        saved_args: dict[str, Any] | None,
        current_args: dict[str, Any],
    ) -> None:
        if isinstance(saved_args, dict):
            diffs = [
                f"{key}: {saved_args[key]!r} -> {current_args[key]!r}"
                for key in sorted(set(saved_args) & set(current_args))
                if saved_args[key] != current_args[key] and key != "resume"
            ]
            if diffs:
                self.info("续训参数与检查点不同: %s", "; ".join(diffs))
            if saved_args.get("lr") is not None and saved_args["lr"] != current_args.get("lr"):
                self.warning("续训时 --lr 变更不会自动生效：优化器/调度器状态已恢复为原学习率")

        best_display = f"{best_sent_acc * 100:.2f}%" if best_sent_acc >= 0 else "N/A"
        self.info(
            "已从 %s 恢复: epoch=%d, global_step=%d, best_sent_acc=%s",
            resume_path,
            last_epoch,
            global_step,
            best_display,
        )

    def log_already_done(self, last_epoch: int, target_epochs: int) -> None:
        self.warning(
            "检查点已完成 %d 个 epoch >= 目标 epochs=%d，无需继续训练",
            last_epoch,
            target_epochs,
        )

    def log_train_step(
        self,
        *,
        epoch: int,
        step_in_epoch: int,
        epoch_steps: int,
        global_step: int,
        window_steps: int,
        tokens: int,
        loss: float,
        homo_loss: float,
        full_loss: float,
        grad_norm: float,
        lr: float,
        samples_per_sec: float,
        window_sec: float,
    ) -> None:
        self.info(
            "Epoch %02d [%d/%d] | loss=%.4f homo=%.4f full=%.4f "
            "| grad=%.3f | lr=%.2e | %.1f samples/s",
            epoch,
            step_in_epoch,
            epoch_steps,
            loss,
            homo_loss,
            full_loss,
            grad_norm,
            lr,
            samples_per_sec,
        )
        if self._writer is not None:
            for tag, value in (
                ("train/loss", loss),
                ("train/homo_loss", homo_loss),
                ("train/full_loss", full_loss),
                ("train/grad_norm", grad_norm),
                ("train/lr", lr),
                ("train/samples_per_sec", samples_per_sec),
            ):
                self._writer.add_scalar(tag, value, global_step)

        self._append_metrics(
            {
                "type": "train_step",
                "epoch": epoch,
                "step": global_step,
                "step_in_epoch": step_in_epoch,
                "window_steps": window_steps,
                "tokens": tokens,
                "loss": loss,
                "homo_loss": homo_loss,
                "full_loss": full_loss,
                "grad_norm": grad_norm,
                "lr": lr,
                "samples_per_sec": samples_per_sec,
                "window_sec": window_sec,
            }
        )

    def log_epoch(
        self,
        *,
        epoch: int,
        total_epochs: int,
        global_step: int,
        train_metrics: dict[str, float],
        val_metrics: dict[str, Any],
        train_sec: float,
        val_sec: float,
        probe_lines: list[str],
        is_best: bool,
        best_sent_acc: float,
        best_epoch: int | None,
        lr: float,
        epoch_path: Path,
        last_path: Path,
        best_path: Path | None,
        extra_lines: list[str] | None = None,
    ) -> None:
        self.info(
            "Epoch %02d/%02d (train %.1fs, val %.1fs) "
            "| train_loss=%.4f (homo=%.4f full=%.4f grad=%.3f) "
            "| val_loss=%.4f (homo=%.4f full=%.4f) "
            "| CharAcc=%.2f%% | SentAcc@1=%.2f%%%s",
            epoch,
            total_epochs,
            train_sec,
            val_sec,
            train_metrics["loss"],
            train_metrics["homo_loss"],
            train_metrics["full_loss"],
            train_metrics["grad_norm"],
            val_metrics["loss"],
            val_metrics["homo_loss"],
            val_metrics["full_loss"],
            val_metrics["char_acc"] * 100,
            val_metrics["sent_acc"] * 100,
            " *新纪录*" if is_best else "",
        )
        self.info(
            "  分域 | 有上文: CharAcc=%.2f%% SentAcc@1=%.2f%% "
            "| 零上文: CharAcc=%.2f%% SentAcc@1=%.2f%%",
            val_metrics["char_acc_with_ctx"] * 100,
            val_metrics["sent_acc_with_ctx"] * 100,
            val_metrics["char_acc_zero_ctx"] * 100,
            val_metrics["sent_acc_zero_ctx"] * 100,
        )
        if extra_lines:
            self.info("%s", "\n".join(extra_lines))
        self.info("%s", "\n".join(probe_lines))

        if is_best and best_path is not None:
            self.info(
                "  * 新纪录! 已保存 %s (Epoch %d | SentAcc@1=%.2f%%)",
                best_path,
                epoch,
                best_sent_acc * 100,
            )
        self.info("  已保存 %s 与 %s", epoch_path, last_path)

        if self._writer is not None:
            epoch_scalars = {
                "train/epoch_loss": train_metrics["loss"],
                "train/epoch_homo_loss": train_metrics["homo_loss"],
                "train/epoch_full_loss": train_metrics["full_loss"],
                "train/epoch_grad_norm": train_metrics["grad_norm"],
                "train/lr_epoch": lr,
                "train/epoch_seconds": train_sec,
                "val/loss": val_metrics["loss"],
                "val/homo_loss": val_metrics["homo_loss"],
                "val/full_loss": val_metrics["full_loss"],
                "val/char_acc": val_metrics["char_acc"],
                "val/sent_acc": val_metrics["sent_acc"],
                "val/char_acc_zero_ctx": val_metrics["char_acc_zero_ctx"],
                "val/sent_acc_zero_ctx": val_metrics["sent_acc_zero_ctx"],
                "val/char_acc_with_ctx": val_metrics["char_acc_with_ctx"],
                "val/sent_acc_with_ctx": val_metrics["sent_acc_with_ctx"],
                "val/seconds": val_sec,
                "val/best_sent_acc": best_sent_acc,
            }
            # 分长度 / 分来源等新增指标自动进 TensorBoard（已写过的键不重复）
            for key, value in val_metrics.items():
                if isinstance(value, float) and f"val/{key}" not in epoch_scalars:
                    epoch_scalars[f"val/{key}"] = value
            for tag, value in epoch_scalars.items():
                self._writer.add_scalar(tag, value, global_step)
            self._writer.add_text(
                "probes",
                "```\n" + "\n".join(probe_lines) + "\n```",
                global_step=global_step,
            )
            self._writer.flush()

        self._append_metrics(
            {
                "type": "val_epoch",
                "epoch": epoch,
                "step": global_step,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "train_sec": train_sec,
                "val_sec": val_sec,
                "lr": lr,
                "best_sent_acc": best_sent_acc,
                "best_epoch": best_epoch,
                "is_best": is_best,
            }
        )
        self._append_metrics(
            {
                "type": "probes",
                "epoch": epoch,
                "step": global_step,
                "lines": probe_lines,
            }
        )
        self.info(SEPARATOR)

    def _append_metrics(self, record: dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
