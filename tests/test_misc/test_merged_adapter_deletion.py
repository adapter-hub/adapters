import pytest
import torch

import adapters
from adapters import AutoAdapterModel, DoRAConfig, DvoRAConfig, LoRAConfig, VeraConfig
from adapters.methods.lora import LoRALayer
from transformers import BertConfig, BertModel


def _model(wrapped):
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32
    )
    if wrapped:
        model = AutoAdapterModel.from_config(config)
    else:
        model = BertModel(config)
        adapters.init(model)
    model.eval()
    for name in ("A", "B"):
        model.add_adapter(name, config=LoRAConfig(r=2, alpha=2, init_weights="bert"))
    return model


def _layers(model):
    return [m for m in model.modules() if isinstance(m, LoRALayer) and "A" in m.loras]


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("overwrite", [False, True])
def test_reject_merged_target_without_mutation(wrapped, active, overwrite):
    model = _model(wrapped)
    layers = _layers(model)
    assert len(layers) > 1
    if active:
        model.set_active_adapters("A")
    before_merge = [layer.weight.detach().clone() for layer in layers]
    model.merge_adapter("A")
    assert all(layer.merged == "A" for layer in layers)
    assert any(not torch.equal(layer.weight, original) for layer, original in zip(layers, before_merge))
    before_delete = {key: value.clone() for key, value in model.state_dict().items()}
    setup = model.active_adapters
    config = model.adapters_config.get("A")
    members = [layer.loras["A"] for layer in layers]
    with pytest.raises(ValueError, match="reset_adapter"):
        if overwrite:
            model.add_adapter("A", config=LoRAConfig(r=4), overwrite_ok=True)
        else:
            model.delete_adapter("A")
    assert model.adapters_config.get("A") == config
    assert model.active_adapters == setup
    assert model.state_dict().keys() == before_delete.keys()
    for key, value in model.state_dict().items():
        assert torch.equal(value, before_delete[key]), key
    assert all(layer.merged == "A" and layer.loras["A"] is member for layer, member in zip(layers, members))
    model.reset_adapter()
    for layer, original in zip(layers, before_merge):
        torch.testing.assert_close(layer.weight, original, atol=1e-7, rtol=1e-5)
    model.delete_adapter("A")
    assert "A" not in model.adapters_config
    model.merge_adapter("B")
    assert all(layer.merged == "B" for layer in layers)
    model.reset_adapter()


def test_delete_only_unmerged_target_while_other_adapter_merged():
    model = _model(False)
    layers = _layers(model)
    model.merge_adapter("A")
    merged_weights = [layer.weight.detach().clone() for layer in layers]
    model.delete_adapter("unknown")
    model.delete_adapter("B")
    assert "B" not in model.adapters_config
    assert all("B" not in layer.loras for layer in layers)
    for layer, weight in zip(layers, merged_weights):
        assert layer.merged == "A"
        assert torch.equal(layer.weight, weight)
    model.reset_adapter()
    model.delete_adapter("A")
    assert "A" not in model.adapters_config


@pytest.mark.parametrize(
    "adapter_config",
    [VeraConfig(vera_b=0.05), DoRAConfig(init_weights="bert"), DvoRAConfig(vera_b=0.05)],
)
@pytest.mark.parametrize("active", [False, True])
def test_merged_variant_rejection_is_atomic(adapter_config, active):
    model = _model(False)
    model.delete_adapter("A")
    model.add_adapter("A", config=adapter_config)
    layers = _layers(model)
    assert layers
    if active:
        model.set_active_adapters("A")
    model.merge_adapter("A")
    before = {key: value.clone() for key, value in model.state_dict().items()}
    setup = model.active_adapters
    with pytest.raises(ValueError, match="reset_adapter"):
        model.delete_adapter("A")
    assert model.state_dict().keys() == before.keys()
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]), key
    assert all(layer.merged == "A" for layer in layers)
    assert model.active_adapters == setup
    model.reset_adapter()
    model.delete_adapter("A")
    assert "A" not in model.adapters_config
