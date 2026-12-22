import pytest
import torch

from adapters import AutoAdapterModel, DvoRAConfig, VeraConfig
from transformers import MistralConfig


@pytest.mark.parametrize("adapter_config", [VeraConfig, DvoRAConfig])
@pytest.mark.parametrize(("kv_heads", "include_mlp"), [(2, False), (4, False), (2, True)])
def test_vera_grouped_query_projections(adapter_config, kv_heads, include_mlp):
    model = AutoAdapterModel.from_config(
        MistralConfig(
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=kv_heads,
            intermediate_size=64,
        )
    ).eval()
    model.add_adapter(
        "task",
        config=adapter_config(vera_b=0.1, intermediate_lora=include_mlp, output_lora=include_mlp),
        set_active=True,
    )
    inputs = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        output = model(inputs).last_hidden_state
        model.merge_adapter("task")
        torch.testing.assert_close(model(inputs).last_hidden_state, output, atol=1e-5, rtol=1e-4)
