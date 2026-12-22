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
"""CPU tests for the Qwen3-TTS talker offline DPO dataset."""

import re
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("verl")
pytest.importorskip("vllm_omni")

from verl_omni.pipelines.qwen3_tts.omni_rollout_adapter import Qwen3TTSRolloutAdapter
from verl_omni.pipelines.qwen3_tts.rollout_utils import QWEN3_TTS_REPLAY_KEY
from verl_omni.pipelines.qwen3_tts.talker_forward import replay_text_ids
from verl_omni.utils.dataset.qwen3_tts_dpo_dataset import Qwen3TTSOfflineDPODataset, qwen3_tts_offline_dpo_collate_fn
from verl_omni.utils.dataset.rl_dataset import create_rl_dataset, get_collate_fn


class _Tokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) % 97 for char in text]}


class _ChatTokenizer:
    """Splits chat markers, newlines and words the way the Qwen tokenizer does."""

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def __call__(self, text, **kwargs):
        pieces = re.findall(r"<\|im_start\|>|<\|im_end\|>|\n|[^<\n]+", text)
        return {"input_ids": [self.vocab.setdefault(piece, len(self.vocab)) for piece in pieces]}


def _codes(frames: int, first: int) -> torch.Tensor:
    codes = torch.arange(frames * 16, dtype=torch.long).reshape(frames, 16) % 31 + 1
    codes[:, 0] = torch.arange(first, first + frames)
    return codes


def _row(**overrides) -> dict:
    return {
        "uid": "a",
        "text": "hello there",
        "chosen_codes": _codes(4, 20),
        "rejected_codes": _codes(2, 30),
        "chosen_score": 0.9,
        "rejected_score": 0.1,
        **overrides,
    }


def _dataset(tmp_path, rows, **config) -> Qwen3TTSOfflineDPODataset:
    frame = pd.DataFrame(
        [
            {
                **row,
                "chosen_codes": torch.as_tensor(row["chosen_codes"]).tolist(),
                "rejected_codes": torch.as_tensor(row["rejected_codes"]).tolist(),
            }
            for row in rows
        ]
    )
    path = tmp_path / "pairs.parquet"
    frame.to_parquet(path)
    return Qwen3TTSOfflineDPODataset(str(path), _Tokenizer(), config=OmegaConf.create(config))


def test_replay_text_keeps_the_role_header_and_text_and_drops_the_generation_trailer():
    tokenizer = _ChatTokenizer()

    ids = replay_text_ids(tokenizer, "hi")

    names = {token: piece for piece, token in tokenizer.vocab.items()}
    assert [names[token] for token in ids] == ["<|im_start|>", "assistant", "\n", "hi"]


def test_dataset_rows_carry_the_same_replay_payload_as_a_grpo_rollout(tmp_path):
    item = _dataset(tmp_path, [_row()])[0]

    rollout = Qwen3TTSRolloutAdapter.postprocess_agent_loop_output(
        SimpleNamespace(
            prompt_ids=[1],
            response_ids=[],
            response_mask=[],
            response_logprobs=None,
            extra_fields={"tts_audio_codes": _codes(4, 20), "tts_text": "hello there"},
        ),
        tokenizer=_Tokenizer(),
        response_length=64,
    )
    expected = rollout.extra_fields[QWEN3_TTS_REPLAY_KEY]
    replay = item["extra_fields"][0][QWEN3_TTS_REPLAY_KEY]
    assert replay["text_ids"] == expected["text_ids"]
    torch.testing.assert_close(replay["audio_codes"], expected["audio_codes"])
    assert item["input_ids"][0].tolist() == rollout.prompt_ids + rollout.response_ids


def test_dataset_rows_mask_the_prompt_slot_and_score_each_branch(tmp_path):
    item = _dataset(tmp_path, [_row()])[0]

    assert item["labels"][0].tolist() == [-100] + _codes(4, 20)[:, 0].tolist()
    assert item["labels"][1].tolist() == [-100] + _codes(2, 30)[:, 0].tolist()
    assert item["position_ids"][1].tolist() == [0, 1, 2]
    assert item["uid"] == ["a", "a"]
    assert item["is_chosen"] == [True, False]
    assert [score.item() for score in item["sample_level_scores"]] == pytest.approx([0.9, 0.1])


@pytest.mark.parametrize(
    ("codes", "message"),
    [
        (torch.zeros((3, 8), dtype=torch.long), r"shape \(frames, 16\)"),
        (torch.zeros((0, 16), dtype=torch.long), "at least one frame"),
        (torch.full((2, 16), 1.5), "integer"),
    ],
)
def test_dataset_rejects_malformed_codec_rows(tmp_path, codes, message):
    dataset = _dataset(tmp_path, [_row(chosen_codes=codes)])

    with pytest.raises(ValueError, match=message):
        dataset[0]


def test_dataset_rejects_dynamic_batch_size_which_can_split_pairs(tmp_path):
    with pytest.raises(ValueError, match="use_dynamic_bsz=false"):
        _dataset(tmp_path, [_row()], use_dynamic_bsz=True)


def test_dataset_rejects_branches_longer_than_max_response_length(tmp_path):
    rows = [_row(), _row(uid="b", chosen_codes=_codes(5, 20))]

    with pytest.raises(ValueError, match="1 pair.*max_response_length=4"):
        _dataset(tmp_path, rows, max_response_length=4)


def test_dataset_strips_text_like_the_rollout_and_rejects_empty_text(tmp_path):
    dataset = _dataset(tmp_path, [_row(text="  hello there \n"), _row(uid="b", text="   ")])

    replay = dataset[0]["extra_fields"][0][QWEN3_TTS_REPLAY_KEY]
    assert replay["text_ids"] == replay_text_ids(_Tokenizer(), "hello there")
    with pytest.raises(ValueError, match="empty text"):
        dataset[1]


def test_rows_without_a_uid_get_distinct_ids_and_separate_extra_info(tmp_path):
    dataset = _dataset(tmp_path, [_row(uid=None), _row(uid=None)])

    first, second = dataset[0], dataset[1]

    assert first["uid"][0] == first["uid"][1] != second["uid"][0]
    first["extra_info"][0]["note"] = "chosen only"
    assert "note" not in first["extra_info"][1]


def test_custom_cls_config_resolves_the_dataset_and_collate_fn(tmp_path):
    path = tmp_path / "pairs.parquet"
    pd.DataFrame(
        [{**_row(), "chosen_codes": _codes(4, 20).tolist(), "rejected_codes": _codes(2, 30).tolist()}]
    ).to_parquet(path)
    data_config = OmegaConf.create(
        {
            "custom_cls": {
                "path": "pkg://verl_omni.utils.dataset.qwen3_tts_dpo_dataset",
                "name": "Qwen3TTSOfflineDPODataset",
                "collate_fn": "qwen3_tts_offline_dpo_collate_fn",
            },
        }
    )

    dataset = create_rl_dataset([str(path)], data_config, _Tokenizer(), None)

    assert isinstance(dataset, Qwen3TTSOfflineDPODataset)
    assert get_collate_fn(data_config) is qwen3_tts_offline_dpo_collate_fn
