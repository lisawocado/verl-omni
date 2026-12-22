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
"""CPU contract for offline DPO on the Qwen3-TTS talker.

Pairs go through the real dataset, collate function, DPO trainer batch helpers,
verl micro-batching, talker adapter and DPO loss. Only FSDP is replaced: a small
in-process worker runs a tiny random Qwen3-TTS model the way the omni engine
pads and scores no-padding batches.
"""

import importlib.util
import json
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("verl")
pytest.importorskip("vllm_omni")
if importlib.util.find_spec("qwen_tts") is None:
    pytest.skip("qwen-tts is an optional dependency", allow_module_level=True)

from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.workers.engine.utils import prepare_micro_batches
from verl.workers.utils.padding import build_attention_mask_from_nested

from verl_omni.pipelines.qwen3_tts.rollout_utils import QWEN3_TTS_REPLAY_KEY
from verl_omni.pipelines.qwen3_tts.talker_training_adapter import Qwen3TTSTalkerAdapter
from verl_omni.trainer.omni.omni_algos import get_omni_loss_fn
from verl_omni.trainer.omni.ray_omni_trainer import OmniDirectPreferenceRayTrainer
from verl_omni.utils.dataset.qwen3_tts_dpo_dataset import (
    Qwen3TTSOfflineDPODataset,
    qwen3_tts_offline_dpo_collate_fn,
)

SUB_CODEBOOK_VOCAB = 32
CODEC_EOS = 50


class _Tokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) % 50 + 1 for char in text]}


def _tiny_talker(tmp_path):
    from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration

    predictor = {
        "vocab_size": SUB_CODEBOOK_VOCAB,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "max_position_embeddings": 64,
        "num_code_groups": 16,
        "layer_types": ["full_attention"],
        "pad_token_id": None,
    }
    talker = {
        "code_predictor_config": predictor,
        "vocab_size": 64,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 64,
        "num_code_groups": 16,
        "text_hidden_size": 8,
        "text_vocab_size": 80,
        "codec_eos_token_id": CODEC_EOS,
        "codec_nothink_id": 51,
        "codec_think_bos_id": 52,
        "codec_think_eos_id": 53,
        "codec_pad_id": 54,
        "codec_bos_id": 55,
        "spk_id": {},
        "codec_language_id": {},
        "rope_scaling": {"rope_type": "default", "type": "default", "mrope_section": [1, 1, 0], "interleaved": True},
    }
    config = Qwen3TTSConfig(
        talker_config=talker,
        speaker_encoder_config={},
        tts_model_type="custom",
        tokenizer_type="12hz",
        tts_pad_token_id=60,
        tts_bos_token_id=61,
        tts_eos_token_id=62,
    )
    config.speaker_encoder_config.dtype = torch.float32
    torch.manual_seed(0)
    model = Qwen3TTSForConditionalGeneration(config)
    speaker_path = tmp_path / "speaker.json"
    speaker_path.write_text(json.dumps([0.1] * 8), encoding="utf-8")
    return Qwen3TTSTalkerAdapter.configure_model(
        model,
        SimpleNamespace(
            use_remove_padding=False,
            override_config={"tts_spk_embed_path": str(speaker_path), "tts_language": "Auto"},
        ),
    )


class _TinyTalkerWorker:
    """Stand-in for the FSDP omni engine: same padding, adapter hook and DPO loss."""

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.loss_fn = get_omni_loss_fn("dpo")
        self.optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-2)
        self.extra_field_rows = []

    def _token_log_probs(self, micro_batch):
        nested_ids = micro_batch["input_ids"]
        lengths = nested_ids.offsets().diff()
        max_len = int(lengths.max())
        model_inputs = {
            "input_ids": torch.nested.to_padded_tensor(nested_ids, padding=0, output_size=(len(lengths), max_len)),
            "attention_mask": build_attention_mask_from_nested(input_ids=nested_ids, max_seq_len=max_len),
        }
        model_inputs = Qwen3TTSTalkerAdapter.prepare_model_inputs(model_inputs, micro_batch, None)
        self.extra_field_rows.append(model_inputs["tts_audio_codes"][:, :, 0].tolist())
        logits = self.model(**model_inputs).logits.float()
        next_ids = torch.roll(model_inputs["input_ids"], shifts=-1, dims=1)
        log_probs = torch.log_softmax(logits, dim=-1).gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
        return torch.nested.as_nested_tensor(
            [row[: int(length)] for row, length in zip(log_probs, lengths, strict=True)], layout=torch.jagged
        )

    def _micro_batches(self, data):
        micro_batches, _ = prepare_micro_batches(data)
        return micro_batches

    def infer_actor_batch(self, data):
        with torch.no_grad():
            rows = [self._token_log_probs(micro) for micro in self._micro_batches(data)]
        return TensorDict({"log_probs": tu.concat_nested_tensors(rows)}, batch_size=[len(data)])

    infer_ref_batch = infer_actor_batch

    def update_actor(self, data):
        metrics = {}
        mini_batches = tu.make_iterator(
            data,
            mini_batch_size=tu.get_non_tensor_data(data, "mini_batch_size", None),
            epochs=tu.get_non_tensor_data(data, "epochs", None),
            seed=tu.get_non_tensor_data(data, "seed", None),
            dataloader_kwargs=tu.get_non_tensor_data(data, "dataloader_kwargs", None),
        )
        for mini_batch in mini_batches:
            self.optimizer.zero_grad()
            for micro in self._micro_batches(mini_batch):
                result = self.loss_fn(
                    config=self.config.actor_rollout_ref.actor,
                    model_output={"log_probs": self._token_log_probs(micro)},
                    data=micro,
                )
                result.loss.backward()
                metrics = {key: value.item() for key, value in result.metrics.items()}
            self.optimizer.step()
        return tu.get_tensordict({}, non_tensor_dict={"metrics": metrics})


def _write_pairs(tmp_path):
    torch.manual_seed(1)
    rows = []
    for uid, text in (("a", "hi"), ("b", "ok go")):
        chosen = torch.randint(1, SUB_CODEBOOK_VOCAB, (4, 16))
        rejected = torch.randint(1, SUB_CODEBOOK_VOCAB, (3, 16))
        chosen[-1, 0] = rejected[-1, 0] = CODEC_EOS
        rows.append(
            {
                "uid": uid,
                "text": text,
                "chosen_codes": chosen.tolist(),
                "rejected_codes": rejected.tolist(),
                "chosen_score": 1.0,
                "rejected_score": 0.2,
            }
        )
    path = tmp_path / "pairs.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return str(path), rows


def _trainer_config():
    config = OmegaConf.create(
        {
            "algorithm": {"sample_source": "offline", "trainer_type": "direct_preference", "paired_preference": True},
            "actor_rollout_ref": {
                "model": {
                    "model_type": "omni_model",
                    "model_stage": "talker",
                    "policy_state_adapters": ("default",),
                    "use_remove_padding": False,
                    "pad_token_id": 0,
                },
                "actor": {
                    "omni_loss": {
                        "loss_mode": "dpo",
                        "average_log_prob": False,
                        "beta": 0.5,
                        "label_smoothing": 0.0,
                        "loss_type": "sigmoid",
                    },
                    "ppo_mini_batch_size": 2,
                    "ppo_micro_batch_size_per_gpu": 1,
                    "ppo_epochs": 1,
                    "data_loader_seed": 0,
                    "shuffle": False,
                },
                "rollout": {"multi_turn": {"enable": False}, "n": 1},
            },
            "data": {
                "train_batch_size": 2,
                "pad_mode": "no_padding",
                "use_dynamic_bsz": False,
                "max_token_len_per_gpu": None,
            },
        }
    )
    OmegaConf.set_struct(config, False)
    return config


def _trainer_batch(trainer, tmp_path):
    path, rows = _write_pairs(tmp_path)
    dataset = Qwen3TTSOfflineDPODataset(path, _Tokenizer(), config=OmegaConf.create({"pad_mode": "no_padding"}))
    batch_dict = qwen3_tts_offline_dpo_collate_fn([dataset[0], dataset[1]])
    trainer.global_batch_size = 2
    return trainer._batch_dict_to_dataproto(batch_dict, trainer._omni_dpo_meta_info()), rows


def test_collated_pairs_reach_the_talker_adapter_in_chosen_rejected_order(tmp_path):
    config = _trainer_config()
    trainer = OmniDirectPreferenceRayTrainer(config)
    batch, rows = _trainer_batch(trainer, tmp_path)
    worker = _TinyTalkerWorker(_tiny_talker(tmp_path), config)
    trainer.ref_policy_wg = worker
    trainer.ref_in_actor = False

    reference = trainer._infer_reference_policy(batch)

    expected = [
        [code[0] for code in rows[0]["chosen_codes"]],
        [code[0] for code in rows[0]["rejected_codes"]],
        [code[0] for code in rows[1]["chosen_codes"]],
        [code[0] for code in rows[1]["rejected_codes"]],
    ]
    seen = [[token for token in row if token] for micro in worker.extra_field_rows for row in micro]
    assert seen == expected
    assert reference.batch["ref_log_prob"].size(0) == 4
    extra_fields = batch.non_tensor_batch["extra_fields"]
    assert [sorted(item) for item in extra_fields] == [[QWEN3_TTS_REPLAY_KEY]] * 4


def test_offline_dpo_steps_on_a_tiny_talker_raise_the_chosen_margin(tmp_path):
    config = _trainer_config()
    trainer = OmniDirectPreferenceRayTrainer(config)
    batch, _ = _trainer_batch(trainer, tmp_path)
    model = _tiny_talker(tmp_path)
    trainer.ref_policy_wg = _TinyTalkerWorker(_tiny_talker(tmp_path), config)
    trainer.actor_rollout_wg = _TinyTalkerWorker(model, config)
    trainer.ref_in_actor = False
    batch = batch.union(trainer._infer_reference_policy(batch))

    first = trainer._update_actor(batch).meta_info["metrics"]
    for _ in range(4):
        last = trainer._update_actor(batch).meta_info["metrics"]

    assert first["actor/dpo_loss"] == pytest.approx(0.6931, abs=1e-3)
    assert last["actor/dpo_loss"] < first["actor/dpo_loss"]
    assert last["actor/reward_margin"] > 0
    assert last["actor/reward_accuracy"] == 1.0
