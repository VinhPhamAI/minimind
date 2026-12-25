# MiniMind Datasets

Place all dataset files in this directory.

## English data (default)

Build it from public Hugging Face datasets (see "Data Sources & Licenses" in the main README):

```bash
python scripts/prepare_data.py --size mini   # pretrain_en_mini, sft_en_mini, dpo_en, rlaif_en, agent_rl_math_en
python scripts/prepare_data.py --size full   # pretrain_en, sft_en, dpo_en, rlaif_en, agent_rl_math_en
```

The training scripts use these files and the English tokenizer in `model/` by default.

## Original Chinese data

Download the files from [ModelScope](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files) or [HuggingFace](https://huggingface.co/datasets/jingyaogong/minimind_dataset), and pass `--tokenizer_path ../model/tokenizer_zh --data_path ../dataset/<file>` to the training scripts.