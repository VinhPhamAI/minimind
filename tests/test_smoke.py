"""Fast smoke tests: package layout, entry points, model and dataset basics. Run with `uv run pytest`."""
import importlib
import json
import subprocess
import sys

import pytest
import torch
from transformers import AutoTokenizer

from minimind.data.lm_dataset import PretrainDataset, SFTDataset
from minimind.model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from minimind.paths import PROJECT_ROOT, TOKENIZER_DIR, TOKENIZER_ZH_DIR

MODULES = [
    "minimind.trainer.train_pretrain",
    "minimind.trainer.train_full_sft",
    "minimind.trainer.train_lora",
    "minimind.trainer.train_distillation",
    "minimind.trainer.train_dpo",
    "minimind.trainer.train_ppo",
    "minimind.trainer.train_grpo",
    "minimind.trainer.train_agent",
    "minimind.trainer.train_tokenizer",
    "minimind.eval.eval_llm",
    "minimind.eval.eval_toolcall",
]
SCRIPTS = ["prepare_data.py", "convert_model.py", "serve_openai_api.py"]


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))


def test_paths_point_at_repo():
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
    for d in (TOKENIZER_DIR, TOKENIZER_ZH_DIR):
        assert (d / "tokenizer.json").is_file() and (d / "tokenizer_config.json").is_file()


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)


def _run(cmd, cwd):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("module", MODULES)
def test_module_cli_help_from_any_directory(module, tmp_path):
    """Entry points must not depend on the current working directory."""
    _run([sys.executable, "-m", module, "--help"], cwd=tmp_path)


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_loads_from_any_directory(script, tmp_path):
    # Load the file without triggering its __main__ block (convert_model.py has no --help and converts right away)
    path = PROJECT_ROOT / "scripts" / script
    _run([sys.executable, "-c", f"import runpy; runpy.run_path({str(path)!r}, run_name='smoke')"], cwd=tmp_path)


def test_tiny_model_forward_backward(tokenizer):
    config = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=tokenizer.vocab_size)
    model = MiniMindForCausalLM(config)
    ids = torch.randint(0, config.vocab_size, (2, 16))
    out = model(ids, labels=ids)
    assert out.logits.shape == (2, 16, config.vocab_size)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_pretrain_dataset_masks_padding(tokenizer, tmp_path):
    path = tmp_path / "pretrain.jsonl"
    path.write_text(json.dumps({"text": "Hello world."}) + "\n")
    input_ids, labels = PretrainDataset(str(path), tokenizer, max_length=32)[0]
    assert input_ids.shape == labels.shape == (32,)
    assert input_ids[0] == tokenizer.bos_token_id
    assert (labels[input_ids == tokenizer.pad_token_id] == -100).all()


def test_sft_dataset_only_trains_on_assistant(tokenizer, tmp_path):
    path = tmp_path / "sft.jsonl"
    conv = [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "It is 4."}]
    path.write_text(json.dumps({"conversations": conv}) + "\n")
    input_ids, labels = SFTDataset(str(path), tokenizer, max_length=128)[0]
    trained = tokenizer.decode(input_ids[labels != -100])
    assert "It is 4." in trained
    assert "What is 2+2?" not in trained
