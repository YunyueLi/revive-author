<div align="center">

<img src="./web/og-card.png" alt="Revive Author — 真假鲁迅盲测与文风微调实验" width="840" />

<h1>Revive Author</h1>

<p>
  <strong>用公有领域作品微调作家文风的端到端开源流水线与盲测站模板</strong><br />
  单卡 Colab GPU 可复现 | 后训练去 AI 腔 + 推理侧约束守边界 | 零服务器成本静态盲测站
</p>

<p>
  <a href="https://luxun.ungetsu.net"><strong>在线体验：真假鲁迅盲测站</strong></a>
  &nbsp;/&nbsp;
  <a href="https://huggingface.co/UNGETSU/revive-author-luxun-qwen2.5-14b-lora"><strong>Hugging Face 权重</strong></a>
  &nbsp;/&nbsp;
  <a href="./README.en.md"><strong>English README</strong></a>
  &nbsp;/&nbsp;
  <a href="#快速开始">快速开始</a>
</p>

<p>
  <a href="https://luxun.ungetsu.net"><img src="https://img.shields.io/badge/Live_Demo-luxun.ungetsu.net-141413?style=flat-square" alt="Live Demo" /></a>
  <a href="https://huggingface.co/UNGETSU/revive-author-luxun-qwen2.5-14b-lora"><img src="https://img.shields.io/badge/LoRA_Weights-Hugging_Face-8f7443?style=flat-square" alt="Hugging Face LoRA Weights" /></a>
  <img src="https://img.shields.io/badge/Base_Model-Qwen2.5--14B-4a4845?style=flat-square" alt="Qwen2.5-14B" />
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-252422?style=flat-square" alt="MIT License" /></a>
</p>

</div>

---

## 一眼看差别：提示词模仿 vs 原文微调 + 推理约束

以 2026 命题第 15 题 **《被名言金句肢解的经典》** 为例（题目：谈谈大家不肯静心读完整本书、却爱收藏“三分钟看完名著”和名人语录的现象）：

| 原版 `Qwen2.5-14B`（仅靠提示词模仿鲁迅） | `Qwen2.5-14B` 微调版（第一轮 LoRA + 推理约束） |
|---|---|
| 在当下的时代里，阅读似乎成了稀罕之事。人们匆匆忙忙，不愿花时间去细细品味一本书籍的内容，只愿意通过视频或者简短的文章来获取信息……真正的知识与智慧并非能通过碎片化的信息瞬间获得……在这个追求快速消费的时代，保持一颗宁静的心去完整阅读一本书显得尤为重要。 | “三分钟看完一部古典小说”，这实在是在催命，要人自杀，不死也得大病一场。我有时想，那些不长进的作者，何妨做些别的书籍呢？现在是会有印本的罢。<br /><br />不过我想，倘使没有“三分钟”这一种特别标本的书籍，那么，有些读者也大概只好永远看不全一部古典小说，九分半钟就来一个“完”的信号。所以“三分钟”倒是正经的法宝。将来不但一切书籍，大抵可以缩小到“三分钟看完”之类，连我们中国人整个的身体精神，也将被压缩下去了。 |

> 更多 9 道留出原文真假盲测与 20 道 2026 现代命题对照，可直接访问在线体验站 [luxun.ungetsu.net](https://luxun.ungetsu.net)（答完可生成 1080×1350 高清成绩单）。

---

## 整体流水线

```mermaid
flowchart LR
    A["公有领域原集<br/>(1918–1936 13 部文集)"] --> B["清洗与去注释<br/>305 篇 / 70 万字"]
    B --> C["按书分层切分<br/>259 训练 / 46 留出"]
    C --> D["倒推现代写作题目<br/>851 条 ChatML SFT"]
    D --> E["单卡 Colab L4 微调<br/>Qwen2.5-14B QLoRA"]
    E --> F["推理侧语境约束<br/>防截断 / 拦旧报章 / 去套话"]
    F --> G["纯静态盲测网站<br/>Cloudflare Workers"]
```

---

## 三个核心实测发现（第一期：鲁迅）

我们在单张 Colab L4 上完成了三组对照实验，用实测数据记录了什么有用、什么会翻车：

| 评测维度 | 原版 + 提示词 | 第一轮全量微调 (v1) | 第二轮缩数据重训 (v2) | 第一轮权重 + 推理约束 |
|---|---:|---:|---:|---:|
| 训练数据规模 | — | 851 条 (`r=32`) | 335 条 (`r=16`) | 沿用 v1（零重训） |
| 盲测半途截断 | 0 | 4 / 12 | 0 / 12 | **0** |
| 2026 命题截断（20 题） | 0 / 20 | 5 / 20 | 0 / 20 | **0 / 20** |
| 旧报章与民国落款命中（20 题） | 0 / 20 | 6 / 20 | 0 / 20 | **0 / 20** |
| 常见 AI 官话套话命中（20 题） | 高 | 2 / 20 | 11 / 20 | **0 / 20** |

1. **只靠提示词洗不掉“AI 腔”**：即使在系统提示词里反复要求克制、白描，原版 14B 依然会自动滑回“在当下的时代里……保持一颗宁静的心”这类说明文模板。
2. **验证集误差更低，不代表文字更像人**：第二轮为了防时代漂移，把数据缩减到 335 条并压低学习率，虽然验证集误差更低，但微调力度压不住基座模型惯性，AI 套话从 `2/20` 反弹到 `11/20`。
3. **后训练立语感，推理约束守边界**：保留第一轮强文风权重，仅在生成外层加上轻量语境提示与自动重采样检查（49 次采样 / 20 题），零重训即可把截断与旧报章落款降为 `0`。

---

## 目录结构（多作家可插拔配置架构）

```text
revive-author/
├── README.md                              # 中文主页（当前文件）
├── README.en.md                           # English README
├── authors/
│   ├── luxun/author.json                  # 第一期完整样例：鲁迅书目、人设、漂移词表与网站品牌配置
│   └── _template/author.json              # 新增作家 / 个人语料的空白配置模板
├── scripts/
│   ├── author_config.py                   # 通用作者配置加载器（零外部依赖）
│   ├── clean_corpus.py                    # --author <id> 清洗公版正文并按书分层划分 train / eval
│   ├── chunk_corpus.py                    # 按自然段切分黄金长度训练片段
│   ├── build_sft_dataset.py               # --author <id> 倒推现代写作题目（OpenAI 兼容接口 / 本机 Ollama）
│   └── audit_eval.py                      # --author <id> 自动化评测审计：截断、漂移词表、套话与残码检查
├── eval/
│   └── modern_prompts_2026.json           # 20 道 2026 现代命题评测集
├── notebooks/
│   ├── 01_train_lora_colab.ipynb          # Colab L4 单卡 QLoRA 微调（Unsloth）
│   └── 02_infer_with_harness_colab.ipynb  # 加载 LoRA 权重 + 推理约束补跑评测
├── web/
│   ├── index.html                         # 配置驱动的单文件盲测站 + 1080×1350 高清成绩单生成
│   ├── data.js                            # 线上鲁迅样例数据（含 site 配置、9 题盲测 + 20 题现代命题）
│   └── og-card.png / luxun-avatar.jpg / favicon.*
└── wrangler.jsonc                         # Cloudflare Workers Static Assets 一键部署配置
```

### 开源权重下载

第一轮 `Qwen2.5-14B-Instruct` 鲁迅 LoRA 权重（Apache 2.0 协议）已托管于 Hugging Face Hub：

- 模型库地址：[UNGETSU/revive-author-luxun-qwen2.5-14b-lora](https://huggingface.co/UNGETSU/revive-author-luxun-qwen2.5-14b-lora)

### 如何扩展一位新作家（或个人文章）

1. 复制 `authors/_template/` 为 `authors/<your-author-id>/`，填写 `author.json`（作者名、书目白名单、系统提示词、时代漂移词表与网站标题文案）。
2. 将公有领域全集或本人授权文本放入 `data/raw/<your-author-id>/`，依次运行：
   ```bash
   python3 scripts/clean_corpus.py --author <your-author-id>
   python3 scripts/chunk_corpus.py
   python3 scripts/build_sft_dataset.py --author <your-author-id> --base-url http://127.0.0.1:11434/v1 --model qwen2.5:14b --limit 5
   ```
3. 将评测结果连同 `author.json` 里的 `site` 字段写入 `web/data.js`，前端标题、徽标、脚注和分享成绩单会自动切换，无需修改 `web/index.html`。

---

## 快速开始

### 方式 A：30 秒本地预览或部署盲测站

仓库内置了完整的鲁迅样例评测数据（`web/data.js`），零构建步骤即可运行：

```bash
git clone https://github.com/YunyueLi/revive-author.git
cd revive-author

# 本地预览
python3 -m http.server -d web 8080
# 打开 http://127.0.0.1:8080

# 验证线上评测数据完整性（截断 / 残码 / 套话审计）
python3 scripts/audit_eval.py web/data.js

# 一键部署到 Cloudflare Workers（纯静态零推理费用）
npx wrangler deploy
```

### 方式 B：从头复现鲁迅微调流水线

**环境要求**：Python 3.10+；训练与推理推荐使用单张 24 GB 显存 GPU（如 Google Colab L4）。

```bash
# 1. 准备公有领域鲁迅全集（兼容 Ac-heron/luxun 目录结构）至 data/raw/ac-heron-luxun/全集
python3 scripts/clean_corpus.py
python3 scripts/chunk_corpus.py

# 2. 倒推写作题目生成 SFT 题库（推荐先离线预览，再用本机 Ollama / vLLM 小规模试跑）
python3 scripts/build_sft_dataset.py --dry-run --limit 5
python3 scripts/build_sft_dataset.py \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen2.5:14b \
  --limit 5

# 3. 将 notebooks/01_train_lora_colab.ipynb 上传至 Google Colab 执行微调
# 4. 运行 notebooks/02_infer_with_harness_colab.ipynb 生成评测 JSON 并写入 web/data.js
```

> **成本提示**：批量倒推题目涉及数百次重复文本改写，强烈建议优先使用本机开源模型（Ollama / vLLM）；若使用外部按量计费接口，请先用 `--limit 5` 抽检并确认关闭高思考（Thinking）档位。

---

## 后续路线图

第一期以**鲁迅**验证了整套端到端闭环，接下来会逐步演进为多作家与个人创作者通用的开源模板：

| 阶段 | 内容 | 状态 |
|---|---|---|
| Phase 1 | 鲁迅公版全集清洗、14B QLoRA、推理约束、在线盲测站与 Hugging Face 开源权重 | 已完成 |
| Phase 2 | 多作家可插拔配置架构（`authors/<id>/author.json` + 配置驱动盲测网页） | 已完成 |
| Phase 3 | 新增更多风格反差大的公有领域作家样例：曹雪芹（前八十回续写对照高鹗版）、朱自清、郁达夫、萧红，以及太宰治、卡夫卡的外文原版作品 | 计划中 |
| Phase 4 | 个人创作者写作分身模板：支持用本人拥有完整版权的公众号、播客逐字稿或书稿微调专属写作模型 | 计划中 |

欢迎在 [Issues](https://github.com/YunyueLi/revive-author/issues) 提名你最想看的下一位公有领域作家，或提交 PR 贡献新的语料清洗器与前端主题。

---

## 版权与合规说明

- **代码与网页模板**：采用 [MIT License](./LICENSE) 开源。
- **公有领域语料与肖像**：本仓库不打包分发大体积模型权重或完整原始全集。鲁迅示范样例正文源自 1936 年逝世的鲁迅先生已进入公有领域的作品；网站头像与预览图肖像源自 Wikimedia Commons 公有领域历史照片 [`LuXun1930.jpg`](https://commons.wikimedia.org/wiki/File:LuXun1930.jpg)（1930 年摄于上海）。
- **使用边界**：使用本模板训练其他风格模型时，请确保仅使用在所在司法辖区已进入公有领域的作品，或你本人拥有完整版权与授权的文本。
