# Plysona

**English** | [繁體中文](README.zh-TW.md)

Plysona personalizes [Maia3](https://github.com/CSSLab/maia3), a model of how humans play chess, to a single player, using that player's own games. The name combines *ply* (a half-move) with *persona*.

With 3,200 of a player's moves, Plysona on Maia3-5M predicts that player better than the general Maia3-23M and Maia3-79M models.

![Results on 54 held-out players](assets/1_main.en.png)

| Model | Stored per player | Probability of the played move (vs Maia3-5M) | Top-1 accuracy |
|---|---:|---:|---:|
| Maia3-5M | – | – | 55.5% |
| Maia3-23M | – | +4.1% | 56.5% |
| Maia3-79M | – | +5.7% | 56.9% |
| [Maia4All](https://arxiv.org/abs/2507.21488) on Maia3-5M (our reimplementation) | 0.5 KB | +6.0% | 56.9% |
| **Plysona on Maia3-5M** | **5 MB** | **+9.3%** | **57.9%** |

The test set is 54 Lichess blitz players from Aug–Sep 2025, none of whom were used while developing the method. For each player, the model learns only from moves played before their last 2,048 moves, and is scored on middlegame positions in those 2,048 moves that the player had never reached before. Error bars are 95% confidence intervals.

## How much personal data is a bigger model worth?

![Personal moves vs model size](assets/2_moves_vs_size.en.png)

On 55 other players (shaded: 95% confidence interval), about 400 of a player's moves match Maia3-23M, and about 610 match Maia3-79M. Stronger players need more moves (90 players, about 10 per 200 rating points):

![Moves needed by rating](assets/3_by_elo.en.png)

Above about 2200, Plysona does not reach Maia3-23M even with 20,000 moves. For these players, use a bigger model.

## Installation

```bash
pip install git+https://github.com/unloke/plysona
```

Requires Python 3.10+. The Maia3-5M weights are downloaded from [Hugging Face](https://huggingface.co/UofTCSSLab/Maia3-5M) on first use.

## Usage

```bash
# train on your games (PGN with clock times, e.g. a Lichess export)
python -m plysona train my_games.pgn --player MyName --out me.plysona

# your most likely moves in a position
python -m plysona predict me.plysona --fen "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3" --opponent-elo 1600
```

```python
from plysona import load_base, read_games, Plysona

base = load_base("cuda")
me = Plysona.train(base, read_games("my_games.pgn", "MyName"))
me.save("me.plysona")
```

To check the effect on your own games, hold out your last 2,048 moves as in the results above:

```python
from plysona import split_recent

train, test = split_recent(read_games("my_games.pgn", "MyName"))
me = Plysona.train(base, train)
log_probs = me.log_probs(test)   # (2048, 4352); log_probs[i, test.move[i]] is the move you played
```

For games without clock times, use `--no-clock` (`use_clock=False`).

## Method

Plysona takes the player's 3,200 most recent moves. It fine-tunes Maia3-5M on them four times, each with the moves in a different order, and averages the four results. Each block also gets a small adapter that depends on the pieces on the board. The weight changes are stored in 4 bits, together with a compact memory of the player's past positions that nudges predictions toward what the player chose in similar positions. See [`plysona/personalize.py`](plysona/personalize.py).

## Limitations

- Tested only on active online blitz players.
- 5 MB per player.
- With fewer than about 200 moves, Plysona learns little, and for players rated 2200 and up it can be worse than plain Maia3-5M.

## Citation

```bibtex
@software{plysona2026,
  author  = {Wu, Kuan-Chieh},
  title   = {Plysona: Personalizing Maia3 to a Single Chess Player},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/unloke/plysona}
}
```

## License

AGPL-3.0, the same as [Maia3](https://github.com/CSSLab/maia3), on which Plysona is built.
