# 蒙古文识别模型训练流程

基于 `MH_ALL（B站竹城的梦抓取）.docx` 构建"蒙古文文本标注 + 对应图像"配对训练数据，
用于训练文本行识别模型，重点压住格变形、词内空格、连写形变三类识别错误。

---

## 0. 源数据实测结论（先看这个）

| 项目 | 实测值 |
|---|---|
| docx 未压缩 XML | 160 MB（本地编辑器加载不动，改用流式解析） |
| 内嵌图片 | **0 张**，纯文本文档 |
| 段落数 | 52,665 |
| 抽出的纯蒙古文片段 | 42,091（唯一 38,328，重复率 8.9%） |
| 唯一蒙古文词 | 20,099 |
| 含 NNBSP 的片段 | 11,655 |
| 含 MVS 的片段 | 8,090 |
| 格附加成分种类 | **66 种** |

语料是**蒙汉词典**（`ᠠ a /1 ɑː аа 〔感〕…`），蒙汉混排。
整段不能直接当标注，必须先抽纯蒙古文片段。

格变形高频样本：`ᠶᠢᠨ`(2691) `ᠤᠨ`(1925) `ᠤ`(1656) `ᠦᠨ`(1535) `ᠦ`(980) `ᠢ`(532)
`ᠳᠤ`(465) `ᠶᠢ`(457) `ᠪᠠᠨ`(308) `ᠪᠡᠨ`(296) `ᠳᠦ`(285) `ᠪᠠᠷ`(241) …

---

## 1. 蒙古文三条硬规则（决定整个流程对错）

来自 W3C 蒙古文版式标准、Unicode UAX #29、民委变形规则，已实测确认：

| 字符 | 码点 | 含义 | 处理规则 |
|---|---|---|---|
| 普通空格 | U+0020 | **词界** | 唯一合法换行/切词点 |
| NNBSP 窄空格 | U+202F | 分写格/词缀 | **不是词界标，前后禁止断词换行** |
| MVS 元音分隔符 | U+180E | 分写词尾 | 禁止断行 |
| FVS | U+180B–180D | 自由变体选择符 | 与前导字母绑定 |
| NIRUGU | U+180A | 可见字干 | 按普通蒙古文字符处理 |

语料实测：U+0020 出现 238,668 次，U+202F 11,017 次，U+180E 9,101 次。

**关键后果**：`str.split()` 会把 U+202F 当空白切开，直接毁掉格变形标注。
必须用 `src/mongolian_text.py` 的 `split_words()`（只认 U+0020）。

**格变形**：NNBSP 之后是格附加成分，随元音和谐变化（`ᠳᠤ`/`ᠳᠦ`、`ᠪᠠᠨ`/`ᠪᠡᠨ`、
`ᠠᠴᠠ`/`ᠡᠴᠡ`）。这些字符是语义内容，**图像增强可以改，标签一个字都不能改**。

---

## 2. 数据目录结构

```
mongolian_ocr/
├── README.md
├── configs/
├── src/
│   ├── mongolian_text.py      # 核心：切词/换行/格切片/规范化
│   ├── metrics.py             # 分层评估指标
│   └── model.py               # CRNN + CTC
├── scripts/
│   ├── 01_extract_corpus.py   # docx -> 段落 JSONL（流式解析）
│   ├── 02_extract_spans.py    # 混排段落 -> 纯蒙古文片段
│   ├── render_browser.py      # Edge HarfBuzz 竖排渲染
│   ├── 03_augment_and_split.py# 旋转 + 增强 + 划分
│   ├── 04_crop_real_images.py # 真实截图裁剪（可选路径）
│   ├── 06_train.py            # CRNN+CTC 训练
│   └── 07_error_analysis.py   # 错误分类 + 人工复核队列
└── data/
    ├── raw/
    │   ├── docx/corpus.jsonl          # 段落语料
    │   └── images/                    # 用户提供的真实截图
    ├── rendered/
    │   ├── vertical/*.png             # 竖排原图（真实版式）
    │   ├── vertical_manifest.jsonl    # 竖排图 -> 标签
    │   └── images/                    # 横排渲染（早期对照）
    ├── dataset/
    │   ├── images/*.png               # 训练图像（竖排原貌，旋转在模型输入层做）
    │   ├── annotations/
    │   │   ├── train.jsonl
    │   │   ├── val.jsonl
    │   │   └── test.jsonl
    │   └── dataset_report.json
    ├── crops/images/                  # 真实截图裁剪结果
    └── reports/
        ├── corpus_stats.json
        ├── spans.jsonl / spans_stats.json
        └── error_analysis/
            ├── error_report.json
            └── review_queue.jsonl
```

---

## 3. 标注格式

每行一个 JSON 对象（JSONL，UTF-8）：

```json
{
  "image": "images/s0001344_aug0.png",
  "label": "ᠠᠮᠠ ᠬᠡᠯᠡ ᠬᠤᠷᠴᠠ",
  "source_id": "s0001344",
  "variant": "aug0",
  "nnbsp": 1,
  "mvs": 0
}
```

| 字段 | 说明 |
|---|---|
| `image` | 相对数据根目录的路径 |
| `label` | 完整 Unicode 字符串，**保留 U+202F/U+180E/FVS 原样** |
| `source_id` | 溯源到原始片段 |
| `variant` | `clean` / `aug0` / `aug1` |
| `nnbsp` / `mvs` | 该标签的控制符计数，用于分层评估抽样 |

真实截图路径额外带 `bbox`、`needs_review`。

**禁止**：把 NNBSP 替换成普通空格、把 MVS 删掉、对 label 做任何 NFC/NFKC 归一化。

---

## 4. 预处理要求

### 4.1 文本侧
1. 流式解析 docx（160 MB XML 不能一次进 DOM）。
2. 抽连续蒙古文片段：只保留由蒙古文字母 + 标点 + 词内控制符 + U+0020 组成的连续串。
3. 按 U+0020 切词，过滤不含蒙古文字母的 token。
4. 保留全部控制符；只去掉 ZWSP/BOM/软连字符。
5. 按 label 分组划分 train/val/test，同一文本绝不跨集（防泄漏）。
6. 超长词（>28 码点）标记 `overlong_word`，训练时剔除或单独处理。

### 4.2 图像侧
1. **不能用 PIL 直接渲染蒙古文**：本机 `raqm=False`，`Mongolian Baiti` 是 OpenType
   连写字体，PIL 抛 `OSError: invalid reference`，且不做 GSUB 变形。
2. 用 **Edge headless**（内置 HarfBuzz）批量渲染 HTML 网格，一次截图整页再切格。
   已验证：字母按位置变形、NNBSP 后格附加成分初形变化、MVS 分写词尾均正确。
3. **蒙古文是竖着写的**：渲染用 `writing-mode: vertical-lr`，数据集里的图像
   始终保持竖排原貌（列从上到下、列间从左到右），增强也在竖排上做。
   旋转到横排**只在模型输入层**（`06_train.py` 的 `LineDataset`）进行——
   CRNN 按水平方向扫序列，逆时针旋转 90° 后竖排的列变成横排的时间步，
   Unicode 词序不变，标签无需改动。推理时对真实竖排截图做完全相同的旋转。
4. 模型输入统一高度 48 px，宽度保留可变长度（CTC 需要）。
5. 图像增强（**仅图像**）：亮度/对比度 ±25%、高斯噪声 σ=2–10、模糊/锐化、
   ±3° 倾斜、随机白边。不改 label。

### 4.3 已生成产物
- 4,000 张竖排图（其中 1,200 张含 NNBSP 格变形）
- 12,000 张训练图：train 9,594 / val 1,209 / test 1,197
- 3,726 个唯一文本分组

---

## 5. 模型训练步骤

```bash
# 1. 抽段落
python3 scripts/01_extract_corpus.py --docx "...docx" \
  --out data/raw/docx/corpus.jsonl --report data/reports/corpus_stats.json

# 2. 抽纯蒙古文片段
PYTHONPATH=src python3 scripts/02_extract_spans.py \
  --input data/raw/docx/corpus.jsonl --out data/reports/spans.jsonl \
  --report data/reports/spans_stats.json

# 3. 选样（含格变形优先）并渲染
python3 scripts/render_browser.py --input data/reports/render_selection.jsonl \
  --out-dir data/rendered/vertical --manifest data/rendered/vertical_manifest.jsonl \
  --limit 0 --batch 80 --cols 8 --cell-w 220 --cell-h 420 --font-size 30 --vertical

# 4. 旋转 + 增强 + 划分
PYTHONPATH=src python3 scripts/03_augment_and_split.py \
  --manifest data/rendered/vertical_manifest.jsonl --image-root data/rendered/vertical \
  --out-dir data/dataset --height 48 --augment-per-sample 2

# 5. 训练（需 pip install torch）
PYTHONPATH=src python3 scripts/06_train.py --data-dir data/dataset --out-dir outputs/run1 \
  --epochs 60 --batch-size 16 --lr 1e-3

# 6. 错误验证
PYTHONPATH=src python3 scripts/07_error_analysis.py \
  --predictions outputs/predictions.jsonl --out-dir data/reports/error_analysis
```

**模型**：CRNN（7 层 CNN 提取水平特征 + 2 层 BiLSTM + Linear）+ CTC。
字符表来自训练语料码点频次，blank=0，**U+202F/U+180E/FVS/U+0020 强制入表**。

**超参**：AdamW lr=1e-3, weight_decay=1e-4；ReduceLROnPlateau(patience=4, factor=0.5)；
grad clip=5.0；60 epoch；batch=16；H=48。

**训练监控**：每轮打印 `CER`、`control_char_error_rate`、`suffix_accuracy`。
只盯 CER 会漏掉格变形退化——控制符错误率必须单独看。

---

## 6. 评估指标

| 指标 | 定义 | 通过线 |
|---|---|---|
| `char_cer` | 全码点编辑距离 / 参考长度 | < 0.05 |
| `word_wer` | 按 U+0020 切词的词级编辑距离 | < 0.10 |
| `word_accuracy` | 1 − WER | > 0.90 |
| `control_char_error_rate` | NNBSP/MVS/FVS 的错误率 | **< 0.02** |
| `word_split_errors` | 控制符被写成空格/丢失的次数 | **= 0** |
| `stem_accuracy` | NNBSP 前词干一致率 | > 0.95 |
| `suffix_accuracy` | NNBSP 后格附加成分一致率 | **> 0.95** |

`word_split_errors` 是硬门槛：拆词会改变语义，即使 CER 很低也不能上线。

---

## 7. 错误验证方式

`07_error_analysis.py` 对每条预测做四类定向检查：

- **A 拆词错误（致命）**：NNBSP/MVS → 普通空格或丢失
- **B 格变形错误**：NNBSP 后的附加成分不一致
- **C 词干形近混淆**：字母替换集中在连写形变位置
- **D 长度异常**：预测长度与参考差 >30%，CTC 对齐失败

输出按严重度排序的 `review_queue.jsonl`，供人工复核。
并给出 `top_confusions`（最高频替换对），用于定向补数据。

**已用模拟预测验证**：500 条中注入 49 处 NNBSP 误切，全部被捕获，
`control_char_error_rate=1.0`，`word_split_errors=49`，正确判定不合格。

**人工抽检建议**：每轮从 val/test 各抽 200 条，重点看含 NNBSP/MVS 的样本；
真实截图另抽 100 条做域外验证（合成图 → 真实截图的域差距是最大风险）。

---

## 8. 数据质量与边界情况

### 必须注意
1. **蒙汉混排**：整段词典条目含拉丁转写、音标、西里尔文、中文释义，必须抽纯蒙古文片段。
2. **重复率 8.4%**：去重或按文本分组划分，否则 val/test 虚高。
3. **格变形覆盖不均**：`ᠶᠢᠨ` 2691 次，低频格可能不足；渲染选样时对含 NNBSP 片段过采样。
4. **域差距（最大风险）**：当前只有浏览器渲染的合成图。真实 B 站截图有压缩伪影、
   复杂背景、不同字体/字号/分辨率。**必须补充真实截图做域外验证**。
5. **连写字形依赖字体**：`Mongolian Baiti` 的 GSUB 变形与真实截图字体可能不同；
   多字体渲染能提升泛化，但本机只有这一款蒙古文字体。
6. **图像增强禁改文本**：任何对 label 的"规范化"都可能制造不存在的词形。
7. **超长词**：>28 码点无法在单行完整渲染，需单独统计与处理。
8. **竖排换行**：只能在 U+0020 处换列；在 NNBSP/MVS 处换行会拆词（用户明确指出）。

### 已知限制
- 本机无 torch/cv2/uharfbuzz，且网络不通（pip 502），训练脚本未在本环境实跑；
  数据处理、渲染、评估、错误验证全部实跑通过。
- `04_crop_real_images.py` 的自动检测基于投影剖面，适合干净截图；
  复杂版面建议人工框选或从视频帧逐帧标注。
- CTC 贪心解码未接语言模型；上线前可加蒙古文词表/格合法性校验做后处理纠错。
- 训练踩坑记录：`build_charset` 曾因 `char2idx` 多 `+1` 导致训练标签与解码查表
  整体错位一格——loss 降到 0.05 但 CER 仍 0.94。已修复并加断言校验。

---

## 9. 实跑训练结果（RTX 4060，60 epoch，2026-12-04）

用 Python 3.12 环境（torch 2.8.0+cu129）实跑，非模拟：

| 指标 | 结果 | 门槛 | 判定 |
|---|---|---|---|
| `char_cer` | **0.0297** | <0.05 | 通过 |
| `word_wer` | 0.1600 | <0.10 | 未通过 |
| `word_accuracy` | 0.8401 | >0.90 | 未通过 |
| `control_char_error_rate` | **0.0191** | <0.02 | 通过 |
| `word_split_errors` | 4 | =0 | 未通过 |
| `stem_accuracy` | 0.8356 | >0.95 | 未通过 |
| `suffix_accuracy` | **0.9820** | >0.95 | 通过 |

- 字符级与格变形达标，词级未达标——错误集中在词干字母替换（409 处）
  与 9 处空格类错误（4 处拆词 + 5 处多插 NNBSP）。
- 训练 25 epoch 后 train loss 降到 0.0002，val CER 稳定在 0.04–0.06，已经过拟合。
  唯一文本仅 3,726 条是主因，继续加 epoch 无收益。
- 产物：`outputs/run1/last.pt`、`test_metrics_fixed.json`、`predictions.jsonl`、
  `error_analysis/review_queue.jsonl`（420 条待人工复核）。
- **未达上线标准**：`word_split_errors` 硬门槛没过。补数据方向——扩大真实语料、
  对含 NNBSP 且词干长的样本过采样、加蒙古文词表后处理纠错；
  并必须补真实截图做域外验证（当前全是浏览器合成图）。

---

## 10. 字形形态识别体系（词首/词中/词尾/独立形）

传统蒙古文同一个字母在四个连写点位写法不同，Unicode 只存名义字符，
字形由字体 GSUB 按上下文生成。本体系直接建模这四种形态：

| 形态 | 连写点位 | 含义 |
|---|---|---|
| `isol` | 前不连、后不连 | 独立形 |
| `init` | 前不连、后连 | 词首形 |
| `medi` | 前连、后连 | 词中形 |
| `fina` | 前连、后不连 | 词尾形 |

**形态标注工具** `src/mongolian_forms.py`：从 Unicode 序列推导每个字母形态，
覆盖 NNBSP 词缀首、MVS 分写前变形。实测：

```
ᠪᠣᠯᠤᠨ᠎ᠠ
→ ᠪ[首] ᠣ[中] ᠯ[中] ᠤ[中] ᠨ[尾·分写前] 〈元音分隔符〉 ᠠ[独]
```

**单字母形态数据**：关键发现——FreeType 无法加载 Mongolian Baiti 的 GSUB
生成字形（`invalid reference`），整词切图又会得到连写串（笔画交叠切不干净）。
最终方案：Edge HarfBuzz 渲染完整上下文串，把上下文字母设为 `color:transparent`
（仍触发 GSUB 变形），目标字母黑色，截图白边裁剪，得到 140 张真实单字形
（35 字母 × 4 形态）。验证 `ᠪ` 四形态 glyph id 分别为 1938/2318/2317/1936，
图像差异测试 205 对形态中 200 对不同。

**形态分类器** `scripts/11_train_form_classifier.py`：多任务 CNN（字母头+形态头），
增强后 ~5600 张。评估采用**留字母验证**（5 个字母完全不参与训练）：
- 形态分类准确率 **90%**（未见字母，真实泛化指标）
- `init`/`medi` 最难区分——实测 `ᠪ` 两者图像差异仅 8.36（fina 差异 84.55）
- 未见字母 `ᠮ` 实测四形态全部识别正确，init/medi 置信度 0.68

字母分类在留字母验证下为 0%：每个字母只有 1 张原始字形，未见字母不可能识别。
要完整识别字母需补多字体/多字号字形样本。

**网页**：`python forms_app.py` → http://127.0.0.1:7861
两个功能：上传单字母图识别形态；输入词查看形态组成。
原行级 OCR 网页仍在 http://127.0.0.1:7860（`python app.py`）。

---

## 11. 端到端单词识别：图像 → 形态组成 + 文字

这是最终交付的形态识别流程。标签不是 Unicode 字符，而是**形态 token 序列**：

```
ᠪᠣᠯᠤᠨ᠎ᠠ
→ ['U+182A.init','U+1823.medi','U+182F.medi','U+1824.medi',
   'U+1828.fina.premvs','<MVS>','U+1820.isol']
```

关键：**无损往返**。FVS（U+180B..180D）与蒙古文标点（如 ᠂ U+1802）
是语义内容，必须带码点进 token（`<FVS:180B>`、`<PUNCT:1802>`），
否则还原时丢失。修复后 12000 条样本全部无损转换，0 丢弃，106 个 token。

训练：`scripts/13_train_form_decoder.py`，CRNN+CTC，60 epoch，RTX 4060。

| 指标 | test 结果 |
|---|---|
| token 错误率 | **0.0197** |
| token 完整匹配率 | 0.8120 |
| **文字完整匹配率** | **0.8120** |

对比之前行级 OCR（标签为 Unicode 字符）的 43% 词准确率，**形态标签把
完整词准确率从 43% 提到 81%**——因为每个字母位置的字形特征更明确，
模型能区分词首/词中/词尾形。

实测输出（示例图）：
```
文字: ᠠ᠂ ᠡᠨᠡ ᠬᠠᠷᠢᠨ ᠪᠣᠯᠤᠨ᠎ᠠ
组成: ᠠ[独] 〈标点〉 〈词界空格〉 ᠡ[首] ᠨ[中] ᠡ[尾] 〈词界空格〉
      ᠬ[首] ᠠ[中] ᠷ[中] ᠢ[中] ᠨ[尾] 〈词界空格〉
      ᠪ[首] ᠣ[中] ᠯ[中] ᠤ[中] ᠨ[尾·分写前] 〈元音分隔符〉 ᠠ[独]
```

网页：`python decode_app.py` → http://127.0.0.1:7862
上传单词图，同时输出还原文字（可复制）与逐字母形态组成。

---

## 12. burgud.com 语料扩展（2026-12-05）

### 12.1 抓取
12 分类并发抓取（12 线程），1468 个文章链接，成功 1457 篇（11 个失效），
4.5 分钟完成。正文在 `<div class="Content">` 的 `<p>` 里。

### 12.2 关键发现：格被降级
burgud 网站把 **NNBSP(U+202F) 写成了普通空格 U+0020**。
例：`ᠡᠵᠢ ᠶᠢᠨ`（错）应为 `ᠡᠵᠢ ᠶᠢᠨ`（属格）。
后果：模型把格后缀当独立词，识别全错。

修复 `scripts/22_fix_burgud_case.py`：
  - 从词典语料学到 29 个高频格附加成分（ᠶᠢᠨ/ᠤᠨ/ᠳᠦ/ᠦᠨ/ᠪᠠᠨ…）
  - 只把「蒙古文字母 + 空格 + 格后缀（完整成词）」的空格换成 NNBSP
  - 修了 192,563 处，且避免误判（动词 ᠦᠵᠡᠵᠤ 不改）

修复前后对比：含 NNBSP 片段 0 → 46,066。

### 12.3 语料与训练
  - 74,711 个片段（67,767 唯一），153 种 token，0 丢弃
  - 筛选 10,000 张渲染（7000 含格/分写标记）
  - 合并词典语料共 22,000 张（train 17994 / val 2009 / test 1997）
  - 重训 35 epoch，best 在 epoch 32（val 82.4%）

| 测试集 | token 错误率 | 完整匹配率 |
|---|---|---|
| 新 test（含大量格变形） | 0.055 | 64.5% |
| 旧 test（简单词典语料） | 0.025 | 77.9% |

新 test 更难（46,066 片段含 NNBSP、30,673 含 MVS、38,119 含 FVS），
64.5% 反映真实格变形场景。旧模型 81.2% 是在简单语料上，不可直接比较。

### 12.4 用户强调的特殊字符
`ᠨ᠎ᠠ` = `ᠨ` + `᠎`(U+180E MVS) + `ᠠ`，标注为
`['U+1828.isol.premvs', '<MVS>', 'U+1820.isol']`，
MVS 前的 ᠨ 标 `premvs`（分写前变形），无损还原已验证。

模型已更新到 `outputs/form_decoder/last.pt`（网页下次启动自动用新模型）。

---

## 13. 精度提升 v3（2026-12-05 晚）

### 13.1 先定位：三个真问题

| 现象 | 实测证据 | 根因 |
|---|---|---|
| 真实截图几乎不可用 | 真实页 113 词，词表命中仅 13.3% | **只训练过 2 词以上短语**，从没见过单独一个短词 |
| 小字全崩 | 合成页 fs20 词准确率 **1.6%**，fs24 单词 19.5%，fs34 27.5% | **单一 28px 字号**，模型对尺度极敏感 |
| 短词漏字 | `ᠳᠤ → ᠳ`、`ᠪᠢ → ᠤᠮ` | 宽度 **4× 下采样**，2 字母词只有 5 帧，CTC 峰合并 |

关键反而**不是**分辨率：实测训练图字宽中位 24px，真实页 26px，二者接近；
真正致命的是「只见过短语」和「只见过一个字号」。

### 13.2 四条改动

1. **补单词语料**：从 77,770 个唯一词型里渲染 60,000 张（24/26/28/30/34/36px 六档，
   每档不同词子集），加上原有 18,000 张短语图。
2. **域随机增强**（`src/augment.py`）：随机尺度(0.62–1.35)、**各向异性缩放**(±12%)、
   旋转±1.8°、错切±0.06、腐蚀/膨胀、高斯模糊、对比度/伽马、高斯噪声、JPEG 45–88。
   各向异性来自实测：真实截图的纵横比与浏览器渲染不同。
3. **模型改造**（`src/model.py`）：宽度下采样 4×→2×（短词帧数翻倍）、
   加入 SE 通道注意力、img_h 48→56、分类头前 dropout。
4. **整页数据微调**：把 100 页合成版式切成 9,036 个带精确包围盒的词图，
   取 80 页做第二阶段微调（`outputs/form_decoder_v3p`）。

整页切分也改了策略：**宁合不拆**。实测词内间隙最大 12px、词间最小 7px，
分布重叠，任何硬阈值都会切碎词；而切碎会丢字母（不可逆），
合成一段只多一个空格（模型自己会补）。阈值扫描结果：

| 切分阈值 | 9 | 12 | 14 | Otsu 自适应 |
|---|---|---|---|---|
| fs32 整页词准确率 | 74.8% | 78.0% | 79.3% | **79.2%** |

### 13.3 结果（同一套测试集、同一套前后处理）

| 评测项 | 旧 v2 | 新 v3p | 变化 |
|---|---|---|---|
| 短语测试 完整匹配 | 64.7% | **71.1%** | +6.4 |
| 单词测试 24px | 19.5% | **70.5%** | +51.0 |
| 单词测试 28px | 53.5% | **70.6%** | +17.1 |
| 单词测试 34px | 27.5% | **71.2%** | +43.7 |
| 合成整页 32px 词准确率 | 48.4% | **79.5%** | +31.1 |
| 合成整页 20px（小字） | 1.1% | **70.0%** | +68.9 |
| 真实截图 词表命中率 | 17.8% | **22.1%** | +4.3 |

单词测试的词型在训练中**完全没出现过**（按词型切分，非按样本），衡量的是泛化。
真实截图无标注文本，词表命中率只是无监督代理指标，受文本生僻程度影响大。

### 13.4 复现命令

```bash
python scripts/32_build_word_list.py            # 词型切分 train/val/test
python scripts/33_render_words.py --per-size 10000 --sizes 24,28,34
python scripts/render_browser.py --input ... --font-size 26/30/36 --vertical --limit 0
python scripts/34_build_unified.py              # 合并短语 + 单词标注
python scripts/35_train_v3.py --epochs 36 --max-train 36000 --batch-size 64 --img-h 56
python scripts/30_render_pages.py --num-pages 100 --save-crops --font-size 32
python scripts/40_build_page_annotations.py
python scripts/35_train_v3.py --data-dir data/ft2 --out-dir outputs/form_decoder_v3p \
    --init outputs/form_decoder_v3/best.pt --epochs 5 --lr 2.5e-4
python scripts/39_eval_all.py --ckpt outputs/form_decoder_v3p/best.pt --tag v3p
python scripts/41_make_report.py                # outputs/report.html
```

### 13.5 还差什么

真实截图剩余错误集中在 `ᠲ/ᠳ`、`ᠤ/ᠦ`、`ᠬ/ᠭ` —— 都是**一点之差**。
低位图里这个点经常糊掉，纯视觉无法判定，需要语言模型（词表/ngram）用上下文消歧。
已实现 `src/lexicon.py` + `src/decoder.py`（束搜索 + 形态语法 + 词表重排），
但在「未见词型」测试集上反而降 2 个点（把正确生僻词改成常用词），
所以默认关闭；等有真实文章标注后再启用会更有价值。

---

### 13.6 外部语料：mgyzy.cn（2026-12-05 晚）

内蒙古民委的蒙古文资源平台，Vue SPA + 登录态接口。公开可取的部分很小：
`/api/publishColumn` + `/api/publishColumnRes/getHomeResByCode` 两个接口，
99 条资源、233 段纯蒙古文、2.47 万字、1,642 个词、其中 **936 个词型是现有 7.7 万词表里没有的**。

价值不在量，在**编码习惯不同**：该站用 MVS（U+180E）表示格附加成分
（如 `ᠤᠯᠤᠰ᠎ᠤᠨ`），而 burgud 用 NNBSP（U+202F）（`ᠤᠯᠤᠰ ᠤᠨ`）。
两种都是规范写法，之前训练数据里 MVS 只有 3 万段、几乎全是分写词尾，
这批语料补上了 MVS 作格界的形态，已渲染 2,338 张（28/32px）。

实测结论（重要）：把这批数据以 15k 规模、lr 1.8e-4 微调 1 轮，
单词测试从 70.5% **掉到 59.7%**，属小样本微调的灾难性遗忘。
所以线上仍用 `form_decoder_v3p`；这批语料留待**全量重训**时按比例并入，
不宜单独做微调。抓取脚本见 `scripts/50_crawl_mgyzy.py`。

顺带下载了站点用的两款官方字体 `data/fonts/GLT{GarqagNarihan,Qagan}Tig.ttf`
（均有 GSUB，可正确连写）。Garqag 笔画明显更粗，适合做字体多样性训练，
但会拉低现有 Baiti 域指标，未启用。

---

## 14. 一句话总结

数据流：**docx 流式解析 → 纯蒙古文片段抽取（保 NNBSP/MVS）→ Edge HarfBuzz 竖排渲染
→ 旋转增强划分 → CRNN+CTC 训练 → 分层评估 + 拆词/格变形定向验证**。
核心原则：**切词只认 U+0020，标签一个控制符都不能动，评估必须拆开看控制符错误率**。
