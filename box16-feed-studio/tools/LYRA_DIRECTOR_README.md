# Lyra Quick Director Toolkit (`d:\aidatabox\lyra_scripts`)

纯标准库 INI 导演剧本工具链：让 Lyra（或你自己）只需写一个易读、无 JSON 转义烦恼的 `.story.ini` 文档，一键完成 **BM25 防重 → 自动分集（支持超长多话 `[CHAPTER N]` 或连续 10–24 镜自动均衡切分） → `.16` TE + `.22` GPU 出图 → `.18` 0.75B VIP 超分 → `.15` Lyra 英文配音 → `bundle.zip` 打包 → 本地 & HuggingFace 语料归档**。

## 常用命令

```powershell
# 1. 开工前扫一眼所有讲过的选题（防撞题）
python d:\aidatabox\lyra_scripts\lyra_director.py topics

# 2. BM25 + 中文 Bigram 搜索既有剧集
python d:\aidatabox\lyra_scripts\lyra_director.py search 博尔赫斯 地图

# 3. 生成空白剧本模板（essay / story / series）
python d:\aidatabox\lyra_scripts\lyra_director.py template series -o d:\aidatabox\lyra_scripts\draft.story.ini

# 4. 预检（语法 + 160-token 提示词检查 + 特写锚点检查 + 实时 BM25 查重，不真正排片）
python d:\aidatabox\lyra_scripts\lyra_director.py check d:\aidatabox\lyra_scripts\draft.story.ini

# 5. 正式提交开拍并等待全部出片 + 归档原始剧本与训练语料（可选 --wish 自动销项）
python d:\aidatabox\lyra_scripts\lyra_director.py shoot d:\aidatabox\lyra_scripts\draft.story.ini --wait --wish HDG-01,HDG-02,HDG-03

# 6. 愿望清单与大课表管理（wishlist.json -> 自动渲染 WISHLIST.md）
python d:\aidatabox\lyra_scripts\lyra_director.py wish list --series heidegger
python d:\aidatabox\lyra_scripts\lyra_director.py wish next --series heidegger -n 3
python d:\aidatabox\lyra_scripts\lyra_director.py wish add --series salon_inbox --title "选题名" --angle "切入点"
python d:\aidatabox\lyra_scripts\lyra_director.py wish new-series --id physics --title "莱拉的物理直觉课"
```

## 关键语法特性

- **`ANCHOR:` + `ANCHOR_CLOSEUP:`**：全身/坐姿镜头用完整 `ANCHOR`（锁定穿搭与鞋袜），标注 `SHOT: closeup` 或 `FRAMING:` 含 `close-up` 时自动切换为 `ANCHOR_CLOSEUP`（防止鞋袜词把大特写镜头拉远）。
- **超长剧本支持**：
  - 支持 `[CHAPTER 1]` / `[CHAPTER 2]` / `[CHAPTER 3]` 显式分话（每话可单独换装换场景覆盖 `ANCHOR:`）；
  - 也支持一口气连续写 `[PANEL 1]` .. `[PANEL 18]`，由 `--chunk 6` 自动均衡切分成 `(1/3)`、`(2/3)`、`(3/3)` 首尾串联的连续剧集。
- **双语台词**：每镜同时写中文 `DIALOGUE:` 与自然英文口语 `SPEECH:`；若遗漏英文则服务端自动单次批量补翻。
- **训练语料沉淀**：每次提交自动保存：
  - 本机：`d:\aidatabox\lyra_scripts\scripts\*.story.ini` + `d:\aidatabox\lyra_scripts\director_corpus.jsonl`
  - Box `.16`：`/data/sdxl_feed/stories/<ep_id>/director.ini` + `/data/sdxl_feed/stories/director_corpus.jsonl`
  - Hugging Face：`kelinslovk/lyra-salon-archive`（每集 `.tar` 内含 `director.ini` + 顶层 `director_corpus.jsonl`）
