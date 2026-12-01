# flake8: noqa: F403,F405
from adapters import WhisperAdapterModel
from hf_transformers.tests.models.whisper.test_modeling_whisper import *
from transformers.testing_utils import require_torch

from .base import AdapterModelTesterMixin


@require_torch
class WhisperAdapterModelTest(AdapterModelTesterMixin, WhisperModelTest):
    all_model_classes = (WhisperAdapterModel,)
    fx_compatible = False

    def test_generate_with_labels(self):
        config, inputs = self.model_tester.prepare_config_and_inputs()
        model = WhisperAdapterModel(config)
        model.add_seq2seq_lm_head("asr")
        model.to(torch_device).eval()

        features = inputs["input_features"]
        labels = inputs["decoder_input_ids"]
        expected = model.generate(input_features=features, max_new_tokens=2)
        generated = model.generate(input_features=features, labels=labels, max_new_tokens=2)
        torch.testing.assert_close(generated, expected)
        self.assertIsNotNone(model(input_features=features, labels=labels).loss)
