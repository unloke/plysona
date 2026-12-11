"""Command line:
    python -m plysona train  GAMES.pgn --player NAME --out NAME.plysona
    python -m plysona predict NAME.plysona --pgn GAME.pgn [--opponent-elo 1500]
    python -m plysona predict NAME.plysona --fen "FEN" [--opponent-elo 1500]
"""
import argparse

import chess
import chess.pgn
import torch

from . import Plysona, load_base, read_games


def main():
    ap = argparse.ArgumentParser(prog="plysona")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="personalize Maia3-5M from a player's games")
    t.add_argument("pgn")
    t.add_argument("--player", required=True, help="the player's name as written in the PGN headers")
    t.add_argument("--out", required=True)
    t.add_argument("--moves", type=int, default=3200, help="number of most recent moves to learn from")
    t.add_argument("--no-clock", action="store_true", help="games have no clock times (skip the time filter)")
    p = sub.add_parser("predict", help="most likely moves of the player in a position")
    p.add_argument("model")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pgn", help="a game; the position after its last move is used")
    g.add_argument("--fen")
    p.add_argument("--opponent-elo", type=int, default=1500)
    p.add_argument("--top", type=int, default=5)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = load_base(device)
    if a.cmd == "train":
        try:
            pos = read_games(a.pgn, a.player, use_clock=not a.no_clock)
        except (OSError, ValueError) as e:
            ap.exit(1, f"error: {e}\n")
        n = min(a.moves, len(pos))
        print(f"{len(pos)} positions found; learning from the most recent {n}")
        if n < 200:
            print("warning: with fewer than about 200 moves, personalization helps little")
        Plysona.train(base, pos, moves=a.moves).save(a.out)
        print(f"saved {a.out}")
    else:
        try:
            model = Plysona.load(a.model, base, device)
            board = None if a.pgn else chess.Board(a.fen)
        except (OSError, ValueError) as e:
            ap.exit(1, f"error: {e}\n")
        if a.pgn:
            with open(a.pgn, encoding="utf-8") as fh:
                board = chess.pgn.read_game(fh).end().board()
        for uci, prob in model.predict(board, a.opponent_elo, a.top):
            print(f"{uci:6s} {prob:6.1%}")


if __name__ == "__main__":
    main()
