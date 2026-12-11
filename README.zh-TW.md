# Plysona

[English](README.md) | **繁體中文**

Plysona 用一位棋手自己的對局，把 [Maia3](https://github.com/CSSLab/maia3)（模仿人類下棋的模型）個人化到這位棋手身上。名字取自 *ply*（半步）和 *persona*（個人）。

只要 3,200 步棋，基於 Maia3-5M 的 Plysona 預測這位棋手，就比通用的 Maia3-23M 和 Maia3-79M 更準。

![54 位保留棋手的結果](assets/1_main.zh-TW.png)

| 模型 | 每人儲存 | 實際那步的機率（相對 Maia3-5M） | 猜中率 |
|---|---:|---:|---:|
| Maia3-5M | – | – | 55.5% |
| Maia3-23M | – | +4.1% | 56.5% |
| Maia3-79M | – | +5.7% | 56.9% |
| [Maia4All](https://arxiv.org/abs/2507.21488)（基於 Maia3-5M，我們的重新實作） | 0.5 KB | +6.0% | 56.9% |
| **Plysona（基於 Maia3-5M）** | **5 MB** | **+9.3%** | **57.9%** |

測試資料是 54 位 Lichess 快棋棋手 2025 年 8–9 月的對局，這些棋手在開發方法時都沒有用過。對每位棋手，模型只用他最後 2,048 步之前的棋學習，並以這 2,048 步中、棋手從沒下過的中局局面評分。誤差線為 95% 信賴區間。

## 個人資料抵得上多大的模型？

![個人步數 vs 模型大小](assets/2_moves_vs_size.zh-TW.png)

在另外 55 位棋手上（陰影為 95% 信賴區間），約 400 步追平 Maia3-23M，約 610 步追平 Maia3-79M。棋力越高，需要的步數越多（90 位棋手，每 200 分約 10 人）：

![依棋力所需步數](assets/3_by_elo.zh-TW.png)

約 2200 分以上，即使用 20,000 步也追不上 Maia3-23M，這類棋手建議直接用較大的模型。

## 安裝

```bash
pip install git+https://github.com/unloke/plysona
```

需要 Python 3.10 以上。第一次使用時會從 [Hugging Face](https://huggingface.co/UofTCSSLab/Maia3-5M) 下載 Maia3-5M 權重。

## 使用

```bash
# 用你的對局訓練（含用時資訊的 PGN，例如 Lichess 匯出檔）
python -m plysona train my_games.pgn --player MyName --out me.plysona

# 你在某局面最可能下的棋
python -m plysona predict me.plysona --fen "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3" --opponent-elo 1600
```

```python
from plysona import load_base, read_games, Plysona

base = load_base("cuda")
me = Plysona.train(base, read_games("my_games.pgn", "MyName"))
me.save("me.plysona")
```

想在自己的對局上驗證效果，可以像上面的結果一樣保留最後 2,048 步：

```python
from plysona import split_recent

train, test = split_recent(read_games("my_games.pgn", "MyName"))
me = Plysona.train(base, train)
log_probs = me.log_probs(test)   # (2048, 4352)；log_probs[i, test.move[i]] 是你實際下的那步
```

沒有用時資訊的對局請加 `--no-clock`（`use_clock=False`）。

## 方法

取棋手最近的 3,200 步，用四種不同順序各微調一次 Maia3-5M，再把四個結果平均。每一層另加一個依盤面棋子而變的小 adapter。權重改動以 4 位元儲存，另外存一份棋手過去局面的精簡記憶，遇到相似局面時把預測往他當時的選擇修正。程式碼見 [`plysona/personalize.py`](plysona/personalize.py)。

## 限制

- 只在活躍的線上快棋棋手上測試過。
- 每人需要 5 MB。
- 少於約 200 步時幾乎學不到東西；這時 2200 分以上的棋手甚至可能比原本的 Maia3-5M 差。

## 引用

```bibtex
@software{plysona2026,
  author  = {Wu, Kuan-Chieh},
  title   = {Plysona: Personalizing Maia3 to a Single Chess Player},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/unloke/plysona}
}
```

## 授權

AGPL-3.0，與 Plysona 所基於的 [Maia3](https://github.com/CSSLab/maia3) 相同。
