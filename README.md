# Transformer from Scratch

An encoder–decoder Transformer for English-to-French translation, implemented in PyTorch. Two training scripts use the same bilingual data pipeline so you can experiment with how the model represents word order.

| Variant | Position information | Training script |
| --- | --- | --- |
| Sinusoidal | Adds fixed sine and cosine vectors to source and target token embeddings. [Model](model.py) | `python train.py` |
| Rotary (RoPE) | Rotates query and key vectors in the first encoder self-attention block and the first decoder's self- and cross-attention blocks. Later blocks use standard attention. [Model](modelRoPE.py) | `python trainRoPE.py` |

## Set up

Use Python 3.12 or newer. The training scripts use Python 3.12 f-string syntax. The first training run downloads the English–French parallel text from Hugging Face. [OPUS Books dataset](https://huggingface.co/datasets/Helsinki-NLP/opus_books)

```sh
git clone https://github.com/MaverickIsKing/TransformerFromScratch.git
cd TransformerFromScratch
python -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy datasets tokenizers tqdm tensorboard
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. Training selects CUDA when available and otherwise uses the CPU.

## Train a translation model

Before starting a full English–French run, change two values in `get_config()`. [Configuration](config.py)

- Set **`seq_len` to 512**. The saved notebook reports maximum lengths of 471 source tokens and 482 target tokens. A source sentence needs two more positions for its boundary tokens, and a target sentence needs one. The default of 350 raises `sentence length overflow` on longer pairs.
- Set **`batch_size` to 1** for a first run with the current dataset code. Its encoder padding mask batches to `(batch, 1, source_length)`, which lines the batch axis up with attention heads. For larger batches, return a per-example encoder mask of shape `(1, 1, source_length)` so the loader produces `(batch, 1, 1, source_length)`. [Mask construction](dataset.py)

Choose one training script from the table. For example, to produce weights for the attention notebook, run this from the repository root.

```sh
python trainRoPE.py
```

The script builds a word-level tokenizer for each language and randomly splits sentence pairs 90/10 for training and validation. Defaults include six encoder and six decoder blocks, eight heads, model width 512, and 20 epochs. After **each training batch**, it greedily decodes two validation examples and prints the source, reference, and prediction. This decoding can take a substantial part of training time.

| Output | Where to find it |
| --- | --- |
| Vocabulary for each language | `tokenizer_en.json` and `tokenizer_fr.json` |
| Weights, optimizer state, epoch, and step | `weights/tmodel_00.pt` after epoch 0, then one checkpoint per epoch |
| Training loss | Run `tensorboard --logdir runs` to view events from `runs/tmodel`. |

Both variants use the same output paths. Give the second run its own `model_folder` and `experiment_name` to keep both sets of results. Leave `preload` as `None` for fresh training. The current preload code restores the optimizer and counters only. Resuming trained weights also requires loading the checkpoint's `model_state_dict` into the model.

## Inspect attention

Once the first RoPE epoch finishes, open the notebook from the repository root. It loads epoch `00` from the configured model folder. Use the same tokenizer files, vocabulary, and model settings that produced the checkpoint. [Attention visualization notebook](attention_visualization.ipynb)

```sh
python -m pip install jupyterlab altair pandas
python -m jupyterlab attention_visualization.ipynb
```

The initial chart shows encoder self-attention for up to 20 source tokens across the first three layers and all eight heads. Hover over a cell to read its token pair and attention weight.
