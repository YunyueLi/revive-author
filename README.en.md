<div align="center">

<img src="./web/og-card.png" alt="Revive Author — Lu Xun Style Fine-Tuning & Blind Test" width="840" />

<h1>Revive Author</h1>

<p>
  <strong>End-to-end LoRA style fine-tuning, generation harness &amp; static blind-test template for public-domain authors</strong><br />
  Reproducible on a single Colab L4 | Post-training removes AI slop + Harness guards modern context | Zero-cost static blind test
</p>

<p>
  <a href="https://luxun.ungetsu.net"><strong>Live Demo: Lu Xun Blind Test</strong></a>
  &nbsp;/&nbsp;
  <a href="https://huggingface.co/UNGETSU/revive-author-luxun-qwen2.5-14b-lora"><strong>Hugging Face Weights</strong></a>
  &nbsp;/&nbsp;
  <a href="./README.md"><strong>中文 README</strong></a>
  &nbsp;/&nbsp;
  <a href="#quick-start">Quick Start</a>
</p>

<p>
  <a href="https://luxun.ungetsu.net"><img src="https://img.shields.io/badge/Live_Demo-luxun.ungetsu.net-141413?style=flat-square" alt="Live Demo" /></a>
  <a href="https://huggingface.co/UNGETSU/revive-author-luxun-qwen2.5-14b-lora"><img src="https://img.shields.io/badge/LoRA_Weights-Hugging_Face-8f7443?style=flat-square" alt="Hugging Face LoRA Weights" /></a>
  <img src="https://img.shields.io/badge/Base_Model-Qwen2.5--14B-4a4845?style=flat-square" alt="Qwen2.5-14B" />
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-252422?style=flat-square" alt="MIT License" /></a>
</p>

</div>

---

## Why This Project?

Prompting a general-purpose LLM to "write like a literary master" usually produces generic essay templates padded with superficial clichés. **Revive Author** explores what happens when you pair **clean public-domain fine-tuning** with a **lightweight generation harness** on a single consumer/Colab GPU.

Our first full example uses **Lu Xun (1881–1936)** — China's most recognizable modern literary voice, fully in the public domain — and ships with an interactive blind-test & 2026 prompt comparison web app at **[luxun.ungetsu.net](https://luxun.ungetsu.net)**.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Public-Domain Corpus<br/>(13 Lu Xun Books, 1918–1936)"] --> B["Clean & Strip Footnotes<br/>305 Articles / 701k Chars"]
    B --> C["Stratified Split<br/>259 Train / 46 Holdout"]
    C --> D["Prompt Inversion<br/>851 ChatML SFT Pairs"]
    D --> E["Single Colab L4<br/>Qwen2.5-14B QLoRA"]
    E --> F["Generation Harness<br/>Anti-Truncation & Era Guard"]
    F --> G["Static Blind-Test Site<br/>Cloudflare Workers"]
```

---

## Key Empirical Findings (Example #1: Lu Xun)

| Metric | Base 14B + Prompt | Round 1 Full LoRA (v1) | Round 2 Smaller Data (v2) | v1 LoRA + Harness |
|---|---:|---:|---:|---:|
| Training Setup | — | 851 pairs (`r=32`) | 335 pairs (`r=16`) | Reuses v1 (no retrain) |
| Blind-Test Truncations | 0 | 4 / 12 | 0 / 12 | **0** |
| 2026 Modern Truncations (20) | 0 / 20 | 5 / 20 | 0 / 20 | **0 / 20** |
| 1920s Newspaper/Date Drift Hits | 0 / 20 | 6 / 20 | 0 / 20 | **0 / 20** |
| Common AI Cliché Hits (20) | High | 2 / 20 | 11 / 20 | **0 / 20** |

1. **Prompting alone fails to remove "AI slop"**: Base `Qwen2.5-14B` falls back to textbook essay structure even with strict style instructions.
2. **Lower validation loss does not equal more authentic voice**: Cutting dataset size and lowering LR in Round 2 improved eval loss, but let generic AI clichés rebound from `2/20` to `11/20`.
3. **Post-training sets the voice; Harness guards the boundary**: Keeping the strong Round 1 LoRA weights and adding a lightweight inference harness eliminated truncations and preset 1920s newspaper/date drift without retraining.

---

## Quick Start

### 1. Preview or Deploy the Static Blind-Test Web App

The repo ships with the live Lu Xun evaluation dataset (`web/data.js`) and requires zero build steps:

```bash
git clone https://github.com/YunyueLi/revive-author.git
cd revive-author

# Local preview
python3 -m http.server -d web 8080

# Audit evaluation data (truncation / artifacts / cliché check)
python3 scripts/audit_eval.py web/data.js

# Deploy to Cloudflare Workers Static Assets
npx wrangler deploy
```

### 2. Reproduce the Full Fine-Tuning Pipeline

Requirements: Python 3.10+ and a single 24 GB GPU (e.g., Google Colab L4).

```bash
# 1. Place public-domain Lu Xun Markdown corpus under data/raw/ac-heron-luxun/全集
python3 scripts/clean_corpus.py
python3 scripts/chunk_corpus.py

# 2. Invert passages into writing prompts (local Ollama / vLLM strongly recommended)
python3 scripts/build_sft_dataset.py --dry-run --limit 5
python3 scripts/build_sft_dataset.py \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen2.5:14b \
  --limit 5

# 3. Run notebooks/01_train_lora_colab.ipynb on Google Colab to train QLoRA
# 4. Run notebooks/02_infer_with_harness_colab.ipynb to generate eval outputs for web/data.js
```

---

### Open LoRA Weights

Download the Round-1 `Qwen2.5-14B-Instruct` Lu Xun LoRA adapter (Apache 2.0) directly from Hugging Face Hub:

- [UNGETSU/revive-author-luxun-qwen2.5-14b-lora](https://huggingface.co/UNGETSU/revive-author-luxun-qwen2.5-14b-lora)

### Adding a New Author (Config-Driven)

Copy `authors/_template/` to `authors/<author-id>/`, fill in `author.json` (book whitelist, persona prompt, drift keywords, and web branding), and run all scripts with `--author <author-id>`. The static blind-test web app reads `DATA.site` automatically without HTML edits.

## Roadmap

| Phase | Milestone | Status |
|---|---|---|
| Phase 1 | Lu Xun public-domain fine-tuning, generation harness, live blind-test app & Hugging Face LoRA weights | Done |
| Phase 2 | Pluggable `authors/<id>/author.json` config architecture & config-driven static web app | Done |
| Phase 3 | Additional public-domain authors: Cao Xueqin (*Dream of the Red Chamber* continuation), Zhu Ziqing, Yu Dafu, Xiao Hong, Osamu Dazai & Franz Kafka (original-language texts) | Planned |
| Phase 4 | Personal creator voice template for blogs, newsletters, podcasts & books you own the rights to | Planned |

---

## License & Attribution

- Code and web template are released under the [MIT License](./LICENSE).
- No third-party model weights or raw full-corpus dumps are distributed in this repo. Lu Xun excerpts are drawn from public-domain works (author died 1936). Portrait assets are derived from the public-domain 1930 photograph [`LuXun1930.jpg`](https://commons.wikimedia.org/wiki/File:LuXun1930.jpg) on Wikimedia Commons.
- When adapting this template to other authors, only use works in the public domain in your jurisdiction or texts to which you hold full rights.
