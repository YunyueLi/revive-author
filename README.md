# Revive Author

> 用公有领域作品微调作家文风的端到端实验与盲测网站模板（第一期完整样例：鲁迅）  
> End-to-end LoRA style fine-tuning, generation harness & static blind-test template for public-domain authors (Example #1: Lu Xun).

在线鲁迅盲测体验：**https://luxun.ungetsu.net**

---

## 简介 / Overview

普通大模型仅靠提示词模仿文学作家时，往往保留浓重的说明文与抒情套话。本仓库整理了一套个人可在单张 Colab GPU 上跑通的轻量文风微调实验流程，内置 **第一期完整样例（鲁迅，1918—1936 公有领域作品）**：

1. **语料清洗与留出划分**：从公有领域文集中剥离出版社注释、目录与多余落款，提前划出留出测试集。
2. **倒推题目构建指令集**：把原文片段反推成「现代写作要求 → 原文」配对数据，让模型学会响应现代命题。
3. **14B 轻量微调（QLoRA）+ 生成侧语境约束（Harness）**：后训练重塑句法与白描节奏，推理侧用语境提示与自动检查减少截断与时代跑偏。
4. **纯静态盲测与对照网站**：单文件前端模板，支持真假盲测、2026 现代命题左右对照与 1080×1350 高清成绩单生成，可一键部署到 Cloudflare Workers（零服务器推理成本）。

## 第一期样例实测对比（鲁迅 / Qwen2.5-14B）

- **基座模型**：`Qwen2.5-14B-Instruct`（4-bit QLoRA，单张 Colab L4）
- **公有领域语料**：13 部鲁迅核心小说、散文与杂文集，清洗后共 305 篇 / 701,553 字（训练集 259 篇、留出测试集 46 篇）
- **盲测与现代命题**：线上包含 9 道真假原文盲测题与 20 道 2026 现代命题对照

| 评测维度 | 第一轮原输出 (v1) | 第二轮缩数据重训 (v2) | 第一轮权重 + 推理约束 |
|---|---|---|---|
| 盲测截断 | 4 / 12 | 0 / 12 | **0** |
| 2026 命题截断（20 题） | 5 / 20 | 0 / 20 | **0 / 20** |
| 旧报章与民国落款命中（20 题） | 6 / 20 | 0 / 20 | **0 / 20** |
| 常见 AI 套话命中（20 题） | 2 / 20 | 11 / 20 | **0 / 20** |

## 目录结构

```text
revive-author/
├── scripts/
│   ├── clean_corpus.py                    # 清洗公版正文并按书分层划分 train / eval
│   ├── chunk_corpus.py                    # 按自然段切分训练片段
│   ├── build_sft_dataset.py               # 倒推写作命题（支持本机 Ollama / vLLM 或 OpenAI 兼容接口）
│   └── audit_eval.py                      # 评测输出审计：截断、旧报章漂移词表、AI 套话与残码检查
├── eval/
│   └── modern_prompts_2026.json           # 20 道 2026 现代命题评测集
├── notebooks/
│   ├── 01_train_lora_colab.ipynb          # Colab L4 单卡 QLoRA 微调（Unsloth）
│   └── 02_infer_with_harness_colab.ipynb  # 加载 LoRA 权重 + 推理约束补跑评测
├── web/
│   ├── index.html                         # 单页盲测、现代命题对照与成绩单生成
│   ├── data.js                            # 线上鲁迅样例评测数据（9 题盲测 + 20 题现代命题）
│   ├── og-card.png / luxun-avatar.jpg / favicon.*
└── wrangler.jsonc                         # Cloudflare Workers Static Assets 部署配置
```

## 快速开始 / Quick Start

### 1. 本地预览盲测网站

克隆仓库后，直接用浏览器打开 `web/index.html`（或运行 `python3 -m http.server -d web 8080`）即可体验内置的鲁迅盲测样例。

使用 [Cloudflare Workers Static Assets](https://developers.cloudflare.com/workers/static-assets/) 部署自己的站点：

```bash
npx wrangler deploy
```

### 2. 运行评测审计

```bash
python3 scripts/audit_eval.py web/data.js
```

### 3. 从头复现鲁迅微调流程

```bash
# 1) 将公有领域鲁迅全集（如 Ac-heron/luxun）放到 data/raw/ac-heron-luxun/全集
python3 scripts/clean_corpus.py
python3 scripts/chunk_corpus.py

# 2) 倒推题目构建微调集（推荐先用 --dry-run 预览，再用本机 Ollama / vLLM 试跑 5 条）
python3 scripts/build_sft_dataset.py --dry-run --limit 5
python3 scripts/build_sft_dataset.py \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen2.5:14b \
  --limit 5

# 3) 将 notebooks/01_train_lora_colab.ipynb 与 02_infer_with_harness_colab.ipynb 上传到 Google Colab 运行
```

## 后续路线图 / Roadmap

- [x] 第一期完整样例：鲁迅公版正文微调、推理约束实验与在线盲测站（https://luxun.ungetsu.net ）
- [ ] 配置化改造：将清洗规则、漂移词表、作者人设与前端文案抽离为独立配置文件，支持零改代码切换作者
- [ ] 扩展更多公有领域作家样例：如《红楼梦》前八十回续写对照高鹗版、朱自清、郁达夫、萧红，以及太宰治、卡夫卡等原语公版作品
- [ ] 个人写作分身模板：支持创作者用本人拥有完整版权的公众号文章、播客文稿或书稿微调专属写作模型

## 版权与开源协议 / License & Attribution

- 本仓库代码与前端网页模板采用 **MIT License** 开源（见 [LICENSE](./LICENSE)）。
- 本仓库不分发第三方大模型权重或完整全集原文。鲁迅示范样例正文取自 1936 年逝世的鲁迅先生已进入公有领域的作品；网站图标与预览图肖像取自 Wikimedia Commons 公有领域历史照片 [`LuXun1930.jpg`](https://commons.wikimedia.org/wiki/File:LuXun1930.jpg)（1930 年摄于上海）。
- 若你使用本模板训练其他作家，请确保仅使用在所在司法辖区已进入公有领域的作品，或你本人拥有完整授权的个人文本。
