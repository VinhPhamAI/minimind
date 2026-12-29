# MiniMind Datasets

Place all dataset files in this directory.

## English data (default)

Build it from public Hugging Face datasets (see "Data Sources & Licenses" in the main README):

```bash
uv run python scripts/prepare_data.py --size mini   # pretrain_en_mini, sft_en_mini, dpo_en, rlaif_en, agent_rl_math_en
uv run python scripts/prepare_data.py --size full   # pretrain_en, sft_en, dpo_en, rlaif_en, agent_rl_math_en
```

The training scripts use these files and the English tokenizer in `src/minimind/model/` by default (paths come from `src/minimind/paths.py`). Everything in this directory except this README is git-ignored.

## Original Chinese data

Download the files from [ModelScope](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files) or [HuggingFace](https://huggingface.co/datasets/jingyaogong/minimind_dataset), and pass `--tokenizer_path src/minimind/model/tokenizer_zh --data_path data/<file>` to the training scripts.