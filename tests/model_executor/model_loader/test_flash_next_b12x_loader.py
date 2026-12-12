# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real-tensor regressions for the regular Flash Next loader backport.

Extract the production definitions to avoid importing unrelated inference
kernels. These tests also run against a source checkout with CPU-only Torch:
pytest --noconftest --import-mode=importlib <this-file>
"""

from __future__ import annotations

import ast
import dataclasses
import heapq
import json
import logging
import math
import runpy
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[3]


def definitions(path, names, namespace=None, *, owner=None):
    """Execute actual source definitions with small dependency substitutes."""
    tree = ast.parse((ROOT / path).read_text())
    if owner is not None:
        tree = next(node for node in tree.body if getattr(node, "name", None) == owner)
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in nodes} == set(names)
    for node in ast.walk(ast.Module(body=nodes, type_ignores=[])):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            node.decorator_list = [
                decorator
                for decorator in node.decorator_list
                if not (
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Name)
                    and decorator.func.id == "instrument"
                )
            ]
    ns = dict(globals(), **(namespace or {}))
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + nodes, type_ignores=[]), path, "exec"), ns)
    return SimpleNamespace(**ns)


@pytest.fixture
def transfer(monkeypatch):
    ns = runpy.run_path(str(ROOT / "vllm/model_executor/weight_transfer.py"))
    module = ModuleType("vllm.model_executor.weight_transfer")
    module.__dict__.update(ns)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.weight_transfer", module)
    module.copy_weight_ = definitions(
        "vllm/model_executor/utils.py", {"copy_weight_"},
        dict(_is_integrated_gpu=lambda device: False),
    ).copy_weight_
    return module


class QueuedWriter:
    """Resolve metadata views to real CPU bytes, deferring destination writes."""

    def __init__(self):
        self.sources = {}
        self.pending = []
        self.reads = []

    def source(self, data):
        meta = torch.empty(data.shape, dtype=data.dtype, device="meta")
        # Retain the storage as well as its identity, just as the native reader does.
        storage = meta.untyped_storage()
        self.sources[storage._cdata] = (storage, data)
        return meta

    def materialize(self, source):
        self.flush()
        if not source.is_meta:
            return source.clone()
        _, data = self.sources[source.untyped_storage()._cdata]
        return data.as_strided(
            source.shape, source.stride(), source.storage_offset()
        ).clone()

    def __call__(self, destination, source):
        if not source.is_meta:
            self.flush()
            return False
        _, data = self.sources[source.untyped_storage()._cdata]
        values = data.as_strided(source.shape, source.stride(), source.storage_offset())
        self.pending.append((destination, values.clone()))
        return True

    def flush(self):
        for destination, data in self.pending:
            destination.copy_(data)
        self.pending.clear()

    def finish(self):
        self.flush()

    def weights(self, files, *, index_path, needs_values, skip):
        with safe_open(files[0], framework="pt", device="cpu") as handle:
            for name in sorted(handle.keys()):
                if skip(name):
                    continue
                self.reads.append(name)
                data = handle.get_tensor(name)
                entry = SimpleNamespace(name=name, shape=data.shape)
                yield name, data if needs_values(entry) else self.source(data)


@pytest.fixture
def loaders(transfer):
    logger = logging.getLogger(__name__)
    logger.info_once = logger.info
    envs = SimpleNamespace(VLLM_CSF_RESIDENT=False)
    csf = definitions(
        "vllm/model_executor/model_loader/csf_scales.py",
        {"decode_nvfp4_csf_scale", "decode_csf_scale_streams"},
        dict(
            logger=logger,
            materialize_weight=transfer.materialize_weight,
            CSF_FIXED_SUFFIX=".nvfp4_csf_fixed",
            CSF_EXCEPTIONS_SUFFIX=".nvfp4_csf_exceptions",
        ),
    )

    class Base:
        def __init__(self, load_config):
            self.load_config = load_config

    default = definitions(
        "vllm/model_executor/model_loader/default_loader.py",
        {"DefaultModelLoader"},
        dict(
            BaseModelLoader=Base,
            logger=logger,
            nn=torch.nn,
            finish_weight_transfers=transfer.finish_weight_transfers,
        ),
    ).DefaultModelLoader
    adapter = definitions(
        "vllm/model_executor/model_loader/b12x_loader.py",
        {"B12xModelLoader", "_is_ple_weight"},
        dict(
            DefaultModelLoader=default,
            logger=logger,
            envs=envs,
            decode_csf_scale_streams=csf.decode_csf_scale_streams,
            weight_transfer=transfer.weight_transfer,
            heapq=heapq,
            math=math,
            time=time,
        ),
    )
    return SimpleNamespace(
        adapter=adapter.B12xModelLoader, default=default, envs=envs, csf=csf, base=Base
    )


@dataclasses.dataclass
class LoadConfig:
    load_format: str = "b12x"
    model_loader_extra_config: dict = dataclasses.field(default_factory=dict)
    safetensors_load_strategy: str | None = None
    device: str | None = None


@pytest.mark.parametrize(
    "options",
    [
        {"io_threads": 0},
        {"io_threads": 17},
        {"io_threads": True},
        {"io_threads": 1.5},
        {"read_mode": "gds"},
        {"enable_multithread_load": True},
        {"unknown": 1},
    ],
)
def test_invalid_options_fail_before_io(loaders, options):
    with pytest.raises(ValueError):
        loaders.adapter(LoadConfig(model_loader_extra_config=options))


def make_loader(loaders, root, files, *, unused=None, prefix=""):
    loader = loaders.adapter(LoadConfig())
    loader._session = QueuedWriter()
    loader._prepare_weights = lambda *args: (
        str(root),
        [str(root / name) for name in files],
        True,
        "model.safetensors.index.json",
    )
    source = loaders.default.Source(
        str(root), None, prefix=prefix, is_unused_weight=unused
    )
    return loader, source


def test_draft_skips_target_files_and_stale_index_entries(tmp_path, loaders):
    save_file(
        {"mtp.weight": torch.arange(8), "target.weight": torch.arange(4)},
        tmp_path / "draft.safetensors",
    )
    (tmp_path / "target.safetensors").write_bytes(b"must never be opened")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "mtp.weight": "draft.safetensors",
                    "target.weight": "target.safetensors",
                }
            }
        )
    )
    loader, source = make_loader(
        loaders,
        tmp_path,
        ["target.safetensors", "draft.safetensors"],
        unused=lambda name: not name.startswith("mtp."),
        prefix="draft.",
    )
    weights = dict(loader._get_weights_iterator(source))
    assert list(weights) == ["draft.mtp.weight"]
    torch.testing.assert_close(
        loader._session.materialize(weights["draft.mtp.weight"]), torch.arange(8)
    )
    assert loader._session.reads == ["mtp.weight"]


def test_mixed_file_ple_views_survive_iterator_and_stay_out_of_direct_reader(
    tmp_path, loaders
):
    names = ["a.weight", "model.ple.ngram_embedding.shard_0.weight", "z.weight"]
    save_file(
        {name: torch.arange(16).reshape(4, 4) + i for i, name in enumerate(names)},
        tmp_path / "mixed.safetensors",
    )
    loader, source = make_loader(loaders, tmp_path, ["mixed.safetensors"])
    weights = dict(loader._get_weights_iterator(source))
    assert list(weights) == names
    assert loader._session.reads == ["a.weight", "z.weight"]
    ple = weights[names[1]]
    assert ple.device.type == "cpu"
    torch.testing.assert_close(ple, torch.arange(16).reshape(4, 4) + 1)
    maps = definitions(
        "vllm/models/qwen4_exp/nvidia/ngram_embedding.py", {"_maps_entry"}
    )
    path, offset = maps._maps_entry(ple.data_ptr())
    assert Path(path) == tmp_path / "mixed.safetensors"
    with open(path, "rb") as stream:
        stream.seek(offset)
        actual = torch.frombuffer(bytearray(stream.read(ple.nbytes)), dtype=ple.dtype)
    torch.testing.assert_close(actual, ple.flatten())


@pytest.mark.parametrize("resident", [False, True])
def test_csf_modes_preserve_values(tmp_path, loaders, transfer, resident):
    # Sixteen rows, two columns: base 1, packed codes 2 and 3 => bytes 3 and 4.
    fixed = torch.cat(
        (
            torch.ones(1, 16, dtype=torch.uint8),
            torch.full((1, 16), 0x32, dtype=torch.uint8),
        ),
        dim=1,
    )
    exceptions = torch.empty(0, dtype=torch.uint32)
    prefix = "expert.weight_scale"
    save_file(
        {
            prefix + ".nvfp4_csf_fixed": fixed,
            prefix + ".nvfp4_csf_exceptions": exceptions,
        },
        tmp_path / "csf.safetensors",
    )
    loader, source = make_loader(loaders, tmp_path, ["csf.safetensors"])
    loaders.envs.VLLM_CSF_RESIDENT = resident
    with transfer.weight_transfer(loader._session):
        weights = dict(loader._get_weights_iterator(source))
    if resident:
        assert all(tensor.is_meta for tensor in weights.values())
        torch.testing.assert_close(
            loader._session.materialize(weights[prefix + ".nvfp4_csf_fixed"]), fixed
        )
    else:
        expected = torch.tensor([[3, 4]] * 16, dtype=torch.uint8)
        torch.testing.assert_close(weights[prefix].view(torch.uint8), expected)


@pytest.mark.parametrize("rank", [0, 1])
def test_parameter_slices_reach_final_destinations(transfer, monkeypatch, rank):
    platform = ModuleType("vllm.platforms")
    platform.current_platform = SimpleNamespace(use_sync_weight_loader=lambda: False)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platform)
    params = definitions(
        "vllm/model_executor/parameter.py",
        {
            "BasevLLMParameter",
            "_ColumnvLLMParameter",
            "RowvLLMParameter",
            "ModelWeightParameter",
            "PackedColumnParameter",
            "PackedvLLMParameter",
            "_adjust_shard_indexes_for_packing",
        },
        dict(
            Parameter=torch.nn.Parameter,
            copy_weight_=transfer.copy_weight_,
            get_tensor_model_parallel_rank=lambda: rank,
            get_tensor_model_parallel_world_size=lambda: 2,
        ),
    )
    writer = QueuedWriter()
    data = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    column = params.ModelWeightParameter(
        data=torch.zeros(4, 4),
        input_dim=1,
        output_dim=0,
        weight_loader=lambda *args: None,
    )
    row = params.ModelWeightParameter(
        data=torch.zeros(8, 2),
        input_dim=1,
        output_dim=0,
        weight_loader=lambda *args: None,
    )
    with transfer.weight_transfer(writer):
        column.load_column_parallel_weight(writer.source(data))
        row.load_row_parallel_weight(writer.source(data))
        transfer.finish_weight_transfers()
    torch.testing.assert_close(column, data[rank * 4 : (rank + 1) * 4])
    torch.testing.assert_close(row, data[:, rank * 2 : (rank + 1) * 2])


@pytest.mark.parametrize("rank", [0, 1])
def test_moe_padded_slices_keep_padding_and_both_gate_shards(transfer, rank):
    methods = definitions(
        "vllm/model_executor/layers/fused_moe/routed_experts.py",
        {"_get_hidden_dim", "_narrow_expert_data_for_padding", "_load_w13", "_load_w2"},
        dict(copy_weight_=transfer.copy_weight_),
        owner="RoutedExperts",
    )
    expert = SimpleNamespace(
        moe_config=SimpleNamespace(
            is_act_and_mul=True, moe_parallel_config=SimpleNamespace(tp_size=2)
        ),
        _get_hidden_dim=methods._get_hidden_dim,
        _narrow_expert_data_for_padding=methods._narrow_expert_data_for_padding,
    )
    gate = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    down = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    w13, w2 = torch.full((12, 6), -1.0), torch.full((6, 6), -1.0)
    writer = QueuedWriter()
    with transfer.weight_transfer(writer):
        for shard, values in (("w1", gate), ("w3", gate + 100)):
            methods._load_w13(expert, w13, 0, shard, writer.source(values), rank)
        methods._load_w2(expert, w2, 1, writer.source(down), rank)
        transfer.finish_weight_transfers()
    expected = torch.full_like(w13, -1)
    expected[:4, :4] = gate[rank * 4 : (rank + 1) * 4]
    expected[6:10, :4] = gate[rank * 4 : (rank + 1) * 4] + 100
    torch.testing.assert_close(w13, expected)
    expected2 = torch.full_like(w2, -1)
    expected2[:4, :4] = down[:, rank * 4 : (rank + 1) * 4]
    torch.testing.assert_close(w2, expected2)


def test_gdn_convolution_slices(transfer):
    loader = definitions(
        "vllm/model_executor/layers/mamba/mamba_mixer2.py",
        {"mamba_v2_sharded_weight_loader"},
        dict(copy_weight=transfer.copy_weight),
    ).mamba_v2_sharded_weight_loader([(8, 0, 0), (4, 2, 1)], 2, 1)
    data = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    writer = QueuedWriter()
    target = torch.full((6, 2), -1.0)
    with transfer.weight_transfer(writer):
        loader(target, writer.source(data))
        transfer.finish_weight_transfers()
    torch.testing.assert_close(target, data[4:])


def test_composed_loader_flushes_before_transform_and_restores_scope(transfer):
    funcs = definitions(
        "vllm/model_executor/model_loader/weight_utils.py",
        {"default_weight_loader", "composed_weight_loader"},
        dict(
            copy_weight_=transfer.copy_weight_,
            flush_weight_transfers=transfer.flush_weight_transfers,
        ),
    )
    writer = QueuedWriter()
    target = torch.zeros(4)
    load = funcs.composed_weight_loader(funcs.default_weight_loader, lambda p: p + 10)
    with pytest.raises(RuntimeError), transfer.weight_transfer(writer):
        load(target, writer.source(torch.arange(4.0)))
        torch.testing.assert_close(target, torch.arange(4.0) + 10)
        raise RuntimeError("load failed")
    funcs.default_weight_loader(target, torch.ones(4))
    torch.testing.assert_close(target, torch.ones(4))


def test_default_loader_finishes_before_weight_tracking(loaders, transfer):
    writer = QueuedWriter()
    target = torch.zeros(4)
    loader = loaders.default(
        LoadConfig(model_loader_extra_config={"enable_weights_track": True})
    )
    loader._init_ep_weight_filter = lambda *args: None
    loader._init_mm_encoder_only_weight_filter = lambda *args: None
    loader.get_all_weights = lambda *args: iter(
        [(None, writer.source(torch.arange(4.0)))]
    )
    loader.track_weights_loading = lambda *args, **kwargs: torch.testing.assert_close(
        target, torch.arange(4.0)
    )

    def load(weights):
        transfer.copy_weight(target, next(weights)[1])
        return {"weight"}

    with transfer.weight_transfer(writer):
        loader.load_weights(
            SimpleNamespace(load_weights=load), SimpleNamespace(quantization=None)
        )
    assert not writer.pending


def test_draft_head_retains_real_values_after_loading(transfer):
    class Head:
        quant_method = object()

    method = definitions(
        "vllm/model_executor/layers/draft_vocab.py",
        {"keep_head_weights"},
        dict(ParallelLMHead=Head, _UNQUANTIZED=()),
        owner="DraftVocab",
    ).keep_head_weights
    vocab = SimpleNamespace(keep_quantized_head=True, head_weights={})
    writer = QueuedWriter()
    values = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
    with transfer.weight_transfer(writer):
        weights = list(
            method(vocab, [("lm_head.weight", writer.source(values))], Head())
        )
    assert not weights[0][1].is_meta
    torch.testing.assert_close(vocab.head_weights["weight"], values)


@pytest.mark.parametrize("shape,values", [((), [2.0]), ((2,), [2.0, 3.0])])
def test_moe_scalar_and_vector_metadata(transfer, shape, values):
    method = definitions(
        "vllm/model_executor/layers/fused_moe/routed_experts.py",
        {"_load_single_value"},
        dict(copy_weight_=transfer.copy_weight_),
        owner="RoutedExperts",
    )._load_single_value
    param = torch.zeros((3, *shape))
    method(None, param, torch.tensor(values), 1)
    torch.testing.assert_close(param[1], torch.tensor(values).reshape(shape))
    assert torch.count_nonzero(param[0]) == torch.count_nonzero(param[2]) == 0


def test_registry_registers_b12x_only_when_selected(loaders, monkeypatch):
    module = ModuleType("vllm.model_executor.model_loader.b12x_loader")
    module.B12xModelLoader = loaders.adapter
    monkeypatch.setitem(sys.modules, module.__name__, module)
    registry = {"safetensors": loaders.default}
    get_loader = definitions(
        "vllm/model_executor/model_loader/__init__.py",
        {"get_model_loader"},
        dict(_LOAD_FORMAT_TO_MODEL_LOADER=registry),
    ).get_model_loader
    assert type(get_loader(LoadConfig(load_format="safetensors"))) is loaders.default
    assert "b12x" not in registry
    assert isinstance(get_loader(LoadConfig()), loaders.adapter)


def test_mtp_filter_uses_the_model_remapping_rules():
    remap = definitions(
        "vllm/models/qwen4_exp/nvidia/mtp.py", {"_remap_mtp_weight_name"}
    )
    unused = definitions(
        "vllm/models/qwen4_exp/nvidia/mtp.py",
        {"is_unused_checkpoint_weight"},
        dict(_remap_mtp_weight_name=remap._remap_mtp_weight_name),
        owner="Qwen4ExpMTP",
    ).is_unused_checkpoint_weight
    for name in (
        "mtp.layers.0.weight",
        "model.language_model.mtp.layers.0.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "mtp.shared_head.head.weight",
    ):
        assert not unused(name)
    for name in ("model.language_model.layers.0.weight", "visual.patch_embed.weight"):
        assert unused(name)


def supported_config():
    parallel = SimpleNamespace(
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=False,
        enable_eplb=False,
    )
    config = SimpleNamespace(
        parallel_config=parallel, device_config=SimpleNamespace(device="cuda:0")
    )
    model = SimpleNamespace(enable_cumem_allocator=False, multimodal_config=None)
    return config, model


@pytest.mark.parametrize(
    "field,value",
    [
        ("tensor_parallel_size", 3),
        ("pipeline_parallel_size", 2),
        ("data_parallel_size", 2),
        ("enable_expert_parallel", True),
    ],
)
def test_unsupported_parallelism_rejected_before_reader_import(loaders, field, value):
    config, model = supported_config()
    setattr(config.parallel_config, field, value)
    with pytest.raises(ValueError, match="TP=1/2"):
        loaders.adapter(LoadConfig()).load_model(config, model)


def test_reader_and_transfer_scope_close_on_load_failure(
    loaders, transfer, monkeypatch
):
    session = QueuedWriter()
    closed = []

    class SessionContext:
        def __init__(self, *args, **kwargs):
            assert kwargs == {"io_threads": 8, "read_mode": "bounce"}

        def __enter__(self):
            return session

        def __exit__(self, *args):
            closed.append(True)

    module = ModuleType("b12x.loader")
    module.DirectWeightSession = SessionContext
    module.capabilities = lambda index: {"host_page_tables": True}
    monkeypatch.setitem(sys.modules, "b12x.loader", module)

    def fail(*args):
        assert transfer.is_weight_transfer_active()
        raise RuntimeError("model load failed")

    monkeypatch.setattr(loaders.base, "load_model", fail, raising=False)
    loader = loaders.adapter(LoadConfig())
    with pytest.raises(RuntimeError, match="model load failed"):
        loader.load_model(*supported_config())
    assert loader._session is None
    assert closed == [True]
    assert not transfer.is_weight_transfer_active()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires Spark CUDA and FlashInfer"
)
def test_native_reader_gdn_slices(tmp_path, transfer):
    from b12x.loader import DirectWeightSession, capabilities

    if not capabilities(torch.cuda.current_device())["host_page_tables"]:
        pytest.skip("requires Spark host page tables")
    data = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    path = tmp_path / "conv.safetensors"
    save_file({"conv.weight": data}, path)
    loader = definitions(
        "vllm/model_executor/layers/mamba/mamba_mixer2.py",
        {"mamba_v2_sharded_weight_loader"},
        dict(copy_weight=transfer.copy_weight),
    ).mamba_v2_sharded_weight_loader([(8, 0, 0), (4, 2, 1)], 2, 1)
    target = torch.empty(6, 2, device="cuda")
    with (
        DirectWeightSession(torch.cuda.current_device(), read_mode="bounce") as session,
        transfer.weight_transfer(session),
    ):
        loader(target, dict(session.weights([path]))["conv.weight"])
        transfer.finish_weight_transfers()
    torch.testing.assert_close(target.cpu(), data[4:])
