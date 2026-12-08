from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosTokenizer
from model.kronos import calc_time_stamps

from .constants import (
    MODEL_ID,
    MODEL_REVISION,
    TOKENIZER_ID,
    TOKENIZER_REVISION,
)


@dataclass(frozen=True)
class KronosEmbeddingMetadata:
    model_id: str
    model_revision: str
    tokenizer_id: str
    tokenizer_revision: str
    lookback: int
    pooling_horizons: tuple[int, ...]
    embedding_dimension: int
    rows: int
    first_date: str
    last_date: str
    data_sha256: str
    device: str


def load_frozen_kronos(
    device: str,
    *,
    model_source: str | Path = MODEL_ID,
    tokenizer_source: str | Path = TOKENIZER_ID,
) -> tuple[KronosTokenizer, Kronos]:
    model_source = str(model_source)
    tokenizer_source = str(tokenizer_source)
    tokenizer_kwargs = {} if Path(tokenizer_source).exists() else {"revision": TOKENIZER_REVISION}
    model_kwargs = {} if Path(model_source).exists() else {"revision": MODEL_REVISION}
    tokenizer = KronosTokenizer.from_pretrained(
        tokenizer_source,
        **tokenizer_kwargs,
    ).to(device)
    model = Kronos.from_pretrained(
        model_source,
        **model_kwargs,
    ).to(device)
    tokenizer.eval()
    model.eval()
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


def extract_kronos_embeddings(
    frame: pd.DataFrame,
    positions: np.ndarray,
    *,
    lookback: int,
    batch_size: int,
    device: str,
    cache_path: Path | None = None,
    pooling_horizons: tuple[int, ...] = (1, 5, 20, 60, 120, 240),
    model_source: str | Path = MODEL_ID,
    tokenizer_source: str | Path = TOKENIZER_ID,
) -> tuple[np.ndarray, KronosEmbeddingMetadata]:
    if positions.size == 0:
        raise ValueError("no rows were selected for Kronos embedding extraction")
    if positions.min() < lookback - 1:
        raise ValueError("selected rows do not have a complete lookback window")
    actual_horizons = tuple(h for h in pooling_horizons if h <= lookback)
    data_hash = _frame_hash(frame)
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        raw_metadata = json.loads(str(cached["metadata"]))
        raw_metadata["pooling_horizons"] = tuple(raw_metadata["pooling_horizons"])
        metadata = KronosEmbeddingMetadata(**raw_metadata)
        cached_positions = cached["positions"]
        if (
            metadata.data_sha256 == data_hash
            and metadata.lookback == lookback
            and metadata.pooling_horizons == actual_horizons
            and np.array_equal(cached_positions, positions)
        ):
            return cached["embeddings"].astype(np.float32), metadata

    tokenizer, model = load_frozen_kronos(
        device,
        model_source=model_source,
        tokenizer_source=tokenizer_source,
    )
    values = _kronos_values(frame)
    stamps = calc_time_stamps(frame["date"]).to_numpy(dtype=np.float32)
    batches: list[np.ndarray] = []
    use_amp = device.startswith("cuda")
    with torch.inference_mode():
        for batch_start in range(0, len(positions), batch_size):
            batch_positions = positions[batch_start : batch_start + batch_size]
            x = np.stack(
                [values[position - lookback + 1 : position + 1] for position in batch_positions]
            ).astype(np.float32)
            x_stamp = np.stack(
                [stamps[position - lookback + 1 : position + 1] for position in batch_positions]
            ).astype(np.float32)
            mean = x.mean(axis=1, keepdims=True)
            std = x.std(axis=1, keepdims=True)
            x = np.clip((x - mean) / (std + 1e-5), -5.0, 5.0)
            x_tensor = torch.from_numpy(x).to(device)
            stamp_tensor = torch.from_numpy(x_stamp).to(device)
            with torch.autocast(
                device_type="cuda" if use_amp else "cpu",
                dtype=torch.float16 if use_amp else torch.bfloat16,
                enabled=use_amp,
            ):
                s1_ids, s2_ids = tokenizer.encode(x_tensor, half=True)
                _, context = model.decode_s1(s1_ids, s2_ids, stamp_tensor)
                pooled = []
                for horizon in actual_horizons:
                    if horizon == 1:
                        pooled.append(context[:, -1, :])
                    else:
                        pooled.append(context[:, -horizon:, :].mean(dim=1))
                batch_embeddings = torch.cat(pooled, dim=1)
            batches.append(batch_embeddings.float().cpu().numpy())
    embeddings = np.concatenate(batches, axis=0).astype(np.float32)
    metadata = KronosEmbeddingMetadata(
        model_id=MODEL_ID,
        model_revision=MODEL_REVISION,
        tokenizer_id=TOKENIZER_ID,
        tokenizer_revision=TOKENIZER_REVISION,
        lookback=lookback,
        pooling_horizons=actual_horizons,
        embedding_dimension=int(embeddings.shape[1]),
        rows=int(embeddings.shape[0]),
        first_date=frame.iloc[int(positions[0])]["date"].date().isoformat(),
        last_date=frame.iloc[int(positions[-1])]["date"].date().isoformat(),
        data_sha256=data_hash,
        device=device,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            embeddings=embeddings,
            positions=positions,
            metadata=json.dumps(asdict(metadata), ensure_ascii=True),
        )
    return embeddings, metadata


def _kronos_values(frame: pd.DataFrame) -> np.ndarray:
    values = frame[["open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float32)
    typical_price = frame[["open", "high", "low", "close"]].mean(axis=1).to_numpy(
        dtype=np.float32
    )
    amount = values[:, 4] * typical_price
    return np.column_stack([values, amount]).astype(np.float32)


def _frame_hash(frame: pd.DataFrame) -> str:
    columns = ["date", "open", "high", "low", "close", "volume"]
    hashed = pd.util.hash_pandas_object(frame[columns], index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()
