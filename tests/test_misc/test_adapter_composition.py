import unittest

import torch

import adapters
from adapters import IA3Config, LoRAConfig, PrefixTuningConfig, SeqBnConfig
from adapters.composition import Average, BatchSplit, Fuse, MultiTask, Parallel, Split, Stack, parse_composition
from tests.test_methods.method_test_impl.utils import ids_tensor
from transformers import BertConfig, BertForSequenceClassification, BertModel
from transformers.testing_utils import require_torch, torch_device


class AdapterCompositionParsingTest(unittest.TestCase):
    def test_parse_lists(self):
        self.assertEqual(Stack("a"), parse_composition("a"))
        self.assertEqual(Stack("a", "b", "c"), parse_composition(["a", "b", "c"]))
        self.assertEqual(Stack("a", Fuse("b", "c")), parse_composition(["a", ["b", "c"]]))

    def test_to_deep(self):
        self.assertRaises(
            ValueError,
            lambda: parse_composition(Stack("a", Fuse("b", Stack(Fuse("c", "d"), "e")))),
        )

    def test_invalid_nesting_fusion(self):
        self.assertRaises(ValueError, lambda: parse_composition(Fuse(Fuse("a", "b"), "c")))
        self.assertRaises(
            ValueError,
            lambda: parse_composition(Fuse(Split("a", "b", splits=128), "c")),
        )

    def test_invalid_nesting_split(self):
        self.assertRaises(
            ValueError,
            lambda: parse_composition(Split("a", Fuse("b", "c"), splits=128)),
        )


@require_torch
class AdapterCompositionTest(unittest.TestCase):
    unsupported_blocks = []

    def get_adapter_config(self):
        return SeqBnConfig()

    def build_model(self):
        model = BertForSequenceClassification(
            BertConfig(
                hidden_size=32,
                num_hidden_layers=4,
                num_attention_heads=4,
                intermediate_size=37,
            )
        )
        adapters.init(model)
        adapter_config = self.get_adapter_config()
        model.add_adapter("a", config=adapter_config)
        model.add_adapter("b", config=adapter_config)
        model.add_adapter("c", config=adapter_config)
        model.add_adapter("d", config=adapter_config)
        model.to(torch_device)
        model.train()

        return model

    def training_pass(self, model):
        inputs = {}
        inputs["input_ids"] = ids_tensor((1, 128), 1000).to(torch_device)
        inputs["labels"] = torch.ones(1, dtype=torch.long).to(torch_device)
        loss = model(**inputs).loss
        loss.backward()

    def batched_training_pass(self, model):
        inputs = {
            "input_ids": ids_tensor((4, 128), 1000).to(torch_device),
            "labels": torch.ones(4, dtype=torch.long).to(torch_device),
        }
        loss = model(**inputs).loss
        loss.backward()

    def test_simple_stack(self):
        if Stack in self.unsupported_blocks:
            self.skipTest("Stack not supported by adapter config.")

        model = self.build_model()
        model.set_active_adapters(Stack("a", "b", "c", "d"))
        self.training_pass(model)

    def test_simple_split(self):
        if Split in self.unsupported_blocks:
            self.skipTest("Split not supported by adapter config.")

        model = self.build_model()
        # pass over split setup
        model.set_active_adapters(Split("a", "b", splits=64))

        self.training_pass(model)

    def test_stacked_split(self):
        if Stack in self.unsupported_blocks or Split in self.unsupported_blocks:
            self.skipTest("Stack or Split not supported by adapter config.")

        model = self.build_model()
        # split into two stacks
        model.set_active_adapters(Split(Stack("a", "b"), Stack("c", "d"), splits=64))

        self.training_pass(model)

    def test_stacked_fusion(self):
        if Stack in self.unsupported_blocks or Fuse in self.unsupported_blocks:
            self.skipTest("Stack or Fuse not supported by adapter config.")

        model = self.build_model()
        model.add_adapter_fusion(Fuse("b", "d"))
        model.to(torch_device)

        # fuse two stacks
        model.set_active_adapters(Fuse(Stack("a", "b"), Stack("c", "d")))

        self.training_pass(model)

    def test_mixed_stack(self):
        if Stack in self.unsupported_blocks or Fuse in self.unsupported_blocks:
            self.skipTest("Stack or Fuse not supported by adapter config.")

        model = self.build_model()
        model.add_adapter_fusion(Fuse("a", "b"))
        model.to(torch_device)

        model.set_active_adapters(Stack("a", Split("c", "d", splits=64), Fuse("a", "b")))

        self.training_pass(model)

    def test_nested_split(self):
        if Split in self.unsupported_blocks:
            self.skipTest("Split not supported by adapter config.")

        model = self.build_model()
        # split into two stacks
        model.set_active_adapters(Split(Split("a", "b", splits=32), "c", splits=64))

        self.training_pass(model)

    def test_parallel(self):
        if Parallel in self.unsupported_blocks:
            self.skipTest("Parallel not supported by adapter config.")

        model = self.build_model()
        model.set_active_adapters(Parallel("a", "b", "c", "d"))

        inputs = {}
        inputs["input_ids"] = ids_tensor((2, 10), 1000)
        logits = model(**inputs).logits
        self.assertEqual(logits.shape, (8, 2))

    def test_nested_parallel(self):
        if Parallel in self.unsupported_blocks or Stack in self.unsupported_blocks:
            self.skipTest("Parallel or Stack not supported by adapter config.")

        model = self.build_model()
        model.set_active_adapters(Stack("a", Parallel(Stack("b", "c"), "d")))

        inputs = {}
        inputs["input_ids"] = ids_tensor((1, 10), 1000)
        logits = model(**inputs).logits
        self.assertEqual(logits.shape, (2, 2))

    def test_multi_task_learning(self):
        if MultiTask in self.unsupported_blocks:
            self.skipTest("MultiTaskLearning not supported by adapter config.")
        tasks = ["a", "b", "c", "d"]
        model = self.build_model()
        model.set_active_adapters(MultiTask(*tasks))
        inputs = {
            "input_ids": ids_tensor((4, 128), 1000).to(torch_device),
            "labels": torch.ones(4, dtype=torch.long).to(torch_device),
        }

        for task_ids in [
            ["a", "c", "b", "d"],
            ["a", "a", "a", "a"],
            ["b", "b", "a", "a"],
        ]:
            with self.subTest(task_ids=task_ids):
                loss = model(**inputs, task_ids=task_ids).loss
                loss.backward()

            with self.subTest(task_ids=task_ids):
                task_ids = [tasks.index(task) for task in task_ids]
                loss = model(**inputs, task_ids=torch.tensor(task_ids)).loss
                loss.backward()

    def test_batch_split(self):
        if BatchSplit in self.unsupported_blocks:
            self.skipTest("BatchSplit not supported by adapter config.")

        model = self.build_model()
        for batch_sizes in [[1, 1, 2], [2, 0, 2], [2, 2, 0]]:
            with self.subTest(batch_sizes=batch_sizes):
                model.set_active_adapters(BatchSplit("a", "b", "c", batch_sizes=batch_sizes))
                self.batched_training_pass(model)

    def test_batch_split_int(self):
        if BatchSplit in self.unsupported_blocks:
            self.skipTest("BatchSplit not supported by adapter config.")

        model = self.build_model()
        model.set_active_adapters(BatchSplit("a", "b", batch_sizes=2))
        self.batched_training_pass(model)

    def test_nested_batch_split_1(self):
        if BatchSplit in self.unsupported_blocks or Stack in self.unsupported_blocks:
            self.skipTest("BatchSplit or Stack not supported by adapter config.")

        model = self.build_model()
        model.set_active_adapters(Stack("a", BatchSplit("b", "c", batch_sizes=[2, 2])))
        self.batched_training_pass(model)

    def test_nested_batch_split_2(self):
        if BatchSplit in self.unsupported_blocks or Stack in self.unsupported_blocks:
            self.skipTest("BatchSplit or Stack not supported by adapter config.")

        model = self.build_model()
        model.set_active_adapters(BatchSplit(Stack("a", "b"), "c", batch_sizes=[2, 2]))
        self.batched_training_pass(model)

    def test_batch_split_invalid(self):
        if BatchSplit in self.unsupported_blocks:
            self.skipTest("BatchSplit not supported by adapter config.")

        model = self.build_model()
        model.set_active_adapters(BatchSplit("a", "b", batch_sizes=[3, 4]))
        with self.assertRaises(IndexError):
            self.batched_training_pass(model)

    def test_batch_split_equivalent(self):
        if BatchSplit in self.unsupported_blocks:
            self.skipTest("BatchSplit not supported by adapter config.")

        model = self.build_model()
        model.set_active_adapters("a")
        model.eval()
        input_ids = ids_tensor((2, 128), 1000)
        output_a = model(input_ids[:1])

        model.set_active_adapters("b")
        output_b = model(input_ids[1:2])

        model.set_active_adapters(BatchSplit("a", "b", batch_sizes=[1, 1]))
        output = model(input_ids)

        self.assertTrue(torch.allclose(output_a[0], output[0][0], atol=1e-6))
        self.assertTrue(torch.allclose(output_b[0], output[0][1], atol=1e-6))

    def test_average(self):
        if Average in self.unsupported_blocks:
            self.skipTest("Average not supported by adapter config.")

        model = self.build_model()
        model.set_active_adapters(Average("a", "b", "c", "d"))

        inputs = {}
        inputs["input_ids"] = ids_tensor((2, 128), 1000)
        logits = model(**inputs).logits
        self.assertEqual(logits.shape, (2, 2))


@require_torch
class IdentityBranchTest(unittest.TestCase):
    def test_outputs_match_separate_forwards(self):
        config = BertConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=4, intermediate_size=32)
        inputs = torch.tensor([[1, 2, 3], [3, 4, 5]])
        for adapter_config in (SeqBnConfig(), LoRAConfig(init_weights="bert"), IA3Config(init_weights="bert")):
            with self.subTest(adapter=type(adapter_config).__name__):
                model = BertModel(config).eval()
                adapters.init(model)
                base = model(inputs).last_hidden_state.detach()
                model.add_adapter("a", config=adapter_config, set_active=True)
                adapted = model(inputs).last_hidden_state.detach()
                self.assertFalse(torch.allclose(base, adapted))
                for names, outputs in [((None, "a"), (base, adapted)), (("a", None), (adapted, base))]:
                    for setup, expected in [
                        (Parallel(*names), torch.cat(outputs)),
                        (BatchSplit(*names, batch_sizes=1), torch.cat([outputs[0][:1], outputs[1][1:]])),
                    ]:
                        with self.subTest(setup=setup):
                            model.set_active_adapters(type(setup).from_dict(setup.to_dict()))
                            actual = model(inputs).last_hidden_state
                            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

                model.set_active_adapters(Parallel(None, None))
                torch.testing.assert_close(model(inputs).last_hidden_state, torch.cat([base, base]))

    def test_unsupported_identity_branch(self):
        with self.assertRaises(ValueError):
            parse_composition(Stack("a", Parallel("b", None)))

        model = BertModel(BertConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=4, intermediate_size=32))
        adapters.init(model)
        model.add_adapter("prefix", config=PrefixTuningConfig(prefix_length=2))
        with self.assertRaisesRegex(ValueError, "identity branches"):
            model.set_active_adapters(Parallel("prefix", None))


class PrefixTuningCompositionTest(AdapterCompositionTest):
    unsupported_blocks = [Split, Fuse, Average]

    def get_adapter_config(self):
        return PrefixTuningConfig()


class LoRACompositionTest(AdapterCompositionTest):
    unsupported_blocks = [Split, Fuse]

    def get_adapter_config(self):
        return LoRAConfig(init_weights="bert")


class IA3CompositionTest(AdapterCompositionTest):
    unsupported_blocks = [Split, Fuse]

    def get_adapter_config(self):
        return IA3Config()
