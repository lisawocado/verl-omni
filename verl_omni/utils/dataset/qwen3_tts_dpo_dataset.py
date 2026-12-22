# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Offline DPO pairs for the Qwen3-TTS talker.

Each preference branch is laid out exactly like a Qwen3-TTS GRPO actor row: a
single prompt slot followed by the codec-0 policy tokens, with the talker
replay payload in ``extra_fields`` so ``Qwen3TTSTalkerAdapter`` can rebuild the
teacher-forced talker inputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset
from verl.utils.dataset.dataset_utils import DatasetPadMode

from verl_omni.pipelines.qwen3_tts.rollout_utils import QWEN3_TTS_REPLAY_KEY
from verl_omni.pipelines.qwen3_tts.talker_forward import NUM_CODEBOOKS, replay_text_ids
from verl_omni.utils.dataset.offline_mllm_dpo_dataset import _read_dataframe, offline_mllm_dpo_collate_fn
from verl_omni.utils.dataset.qwen3_omni_transform import IGNORE_INDEX

__all__ = ["Qwen3TTSOfflineDPODataset", "qwen3_tts_offline_dpo_collate_fn"]


def _codec_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        codes = value
    else:
        rows = [np.asarray(row) for row in value]
        codes = torch.as_tensor(np.stack(rows)) if rows else torch.zeros((0, NUM_CODEBOOKS), dtype=torch.long)
    if codes.is_floating_point() or codes.is_complex() or codes.dtype == torch.bool:
        raise ValueError("Qwen3-TTS codec codes must be integer IDs.")
    if codes.ndim != 2 or codes.shape[-1] != NUM_CODEBOOKS:
        raise ValueError(f"Qwen3-TTS codec codes must have shape (frames, {NUM_CODEBOOKS}).")
    if codes.shape[0] == 0:
        raise ValueError("Qwen3-TTS preference branches must contain at least one frame.")
    return codes.long()


def _branch(text_ids: list[int], codes: torch.Tensor) -> dict[str, Any]:
    policy_ids = codes[:, 0]
    labels = torch.cat((torch.tensor([IGNORE_INDEX]), policy_ids))
    return {
        # GRPO rollouts replace the text prompt with this single slot (see Qwen3TTSRolloutAdapter).
        "input_ids": torch.cat((torch.tensor([0]), policy_ids)),
        "position_ids": torch.arange(labels.numel()),
        "labels": labels,
        "loss_mask": labels.ne(IGNORE_INDEX),
        "extra_fields": {QWEN3_TTS_REPLAY_KEY: {"text_ids": text_ids, "audio_codes": codes}},
    }


class Qwen3TTSOfflineDPODataset(Dataset):
    """Read Qwen3-TTS preference pairs as adjacent chosen/rejected talker rows.

    Rows need a text column and chosen/rejected codec columns of shape
    ``(frames, 16)``; scores and ``uid`` are optional. Column names come from
    ``text_key``, ``chosen_key``, ``rejected_key``, ``win_score_key`` and
    ``lose_score_key`` in the data config. Codes must come from the Qwen3-TTS
    rollout vocabulary: codec-0 in ``[1, codebook)`` or EOS, with EOS only as the
    last frame, and at most ``data.max_response_length`` frames.
    """

    def __init__(self, data_files, tokenizer, processor=None, config: DictConfig | None = None, max_samples: int = -1):
        del processor
        if config is None:
            raise ValueError("Qwen3TTSOfflineDPODataset requires a data config.")
        if config.get("use_dynamic_bsz", False):
            raise ValueError("Qwen3-TTS offline DPO requires data.use_dynamic_bsz=false so pairs stay together.")
        self.tokenizer = tokenizer
        self.text_key = config.get("text_key", "text")
        self.chosen_key = config.get("chosen_key", "chosen_codes")
        self.rejected_key = config.get("rejected_key", "rejected_codes")
        self.win_score_key = config.get("win_score_key", "chosen_score")
        self.lose_score_key = config.get("lose_score_key", "rejected_score")
        self.data_source = config.get("data_source", "qwen3_tts_dpo")
        self.dataframe = _read_dataframe(data_files)
        if max_samples is not None and max_samples > 0:
            self.dataframe = self.dataframe.iloc[:max_samples]
        missing = {self.text_key, self.chosen_key, self.rejected_key} - set(self.dataframe.columns)
        if missing:
            raise ValueError(f"Qwen3-TTS DPO data is missing required columns: {sorted(missing)}")
        max_frames = config.get("max_response_length", None)
        if max_frames is not None:
            frames = np.maximum(self.dataframe[self.chosen_key].map(len), self.dataframe[self.rejected_key].map(len))
            overlong = int((frames > max_frames).sum())
            if overlong:
                raise ValueError(
                    f"{overlong} pair(s) have more codec frames than data.max_response_length={max_frames}."
                )

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, item: int) -> dict[str, Any]:
        row = self.dataframe.iloc[item].to_dict()
        text = str(row[self.text_key]).strip()
        if not text:
            raise ValueError(f"Qwen3-TTS DPO row {item} has empty text.")
        text_ids = replay_text_ids(self.tokenizer, text)
        chosen = _branch(text_ids, _codec_tensor(row[self.chosen_key]))
        rejected = _branch(text_ids, _codec_tensor(row[self.rejected_key]))
        paired: dict[str, Any] = {key: [chosen[key], rejected[key]] for key in chosen}
        uid = row.get("uid")
        uid = str(item) if uid is None or pd.isna(uid) or uid == "" else str(uid)
        data_source = row.get("data_source") or self.data_source
        paired.update(
            uid=[uid, uid],
            sample_level_scores=[
                torch.tensor([float(row.get(self.win_score_key, 1.0))]),
                torch.tensor([float(row.get(self.lose_score_key, 0.0))]),
            ],
            data_source=[data_source, data_source],
            modality=["audio", "audio"],
            extra_info=[{"index": int(item), "modality": "audio"} for _ in range(2)],
            is_chosen=[True, False],
        )
        return paired


def qwen3_tts_offline_dpo_collate_fn(features: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate Qwen3-TTS pairs into adjacent ``[chosen0, rejected0, ...]`` no-padding rows."""
    return offline_mllm_dpo_collate_fn(features, pad_mode=DatasetPadMode.NO_PADDING)
