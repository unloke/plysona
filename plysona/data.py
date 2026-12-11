"""Turn a player's games (PGN) into the positions Plysona learns from.

Each position is the board before one of the player's moves, stored the way Maia3 reads it:
the last 8 boards (oldest first, padded with the first board at the start of a game), each seen
from the side to move. Games need both players' ratings and at least 12 plies. Within a game,
the first 10 plies are skipped, reading stops at ply 300, and (if the games have clock times)
positions where either side has less than 30 seconds left are skipped.
"""
from dataclasses import dataclass

import chess
import chess.pgn
import numpy as np
import pandas as pd


def _move_table():
    moves = []
    for r in range(8):
        for f in range(8):
            s = chess.square_name(chess.square(f, r))
            for tr in range(8):
                for tf in range(8):
                    moves.append(s + chess.square_name(chess.square(tf, tr)))
    for a in "abcdefgh":
        for b in "abcdefgh":
            for p in "qrbn":
                moves.append(f"{a}7{b}8{p}")
    return moves


MOVES = _move_table()                      # index -> UCI move, from the side to move's view
MOVE_INDEX = {m: i for i, m in enumerate(MOVES)}


def _mirror(uci):
    return uci[0] + str(9 - int(uci[1])) + uci[2] + str(9 - int(uci[3])) + uci[4:]


def _encode(board):
    b = board.mirror() if board.turn == chess.BLACK else board
    a = np.zeros(64, np.int8)
    for sq, pc in b.piece_map().items():
        a[sq] = pc.piece_type + (6 if pc.color == chess.BLACK else 0)
    return a


def _uci_index(move, white_to_move):
    return MOVE_INDEX.get(move.uci() if white_to_move else _mirror(move.uci()))


def history_boards(board):
    """8-board history of a python-chess Board (uses its move stack), oldest first."""
    b = board.copy()
    hist = [_encode(b)]
    while b.move_stack and len(hist) < 8:
        b.pop()
        hist.append(_encode(b))
    hist = hist[::-1]
    return np.stack([hist[0]] * (8 - len(hist)) + hist)


def legal_indices(board):
    return np.array(sorted(i for i in (_uci_index(m, board.turn == chess.WHITE) for m in board.legal_moves)
                           if i is not None), np.int64)


@dataclass
class Positions:
    """One row per position, oldest first."""
    boards: np.ndarray      # (n, 8, 64) int8
    move: np.ndarray        # (n,) move played (index into MOVES)
    self_elo: np.ndarray    # (n,) the player's rating in that game
    oppo_elo: np.ndarray    # (n,) the opponent's rating
    game_ts: np.ndarray     # (n,) game start, unix seconds
    legal: list             # n arrays of legal move indices

    def __len__(self):
        return len(self.move)

    def take(self, idx):
        idx = np.asarray(idx, np.int64)
        return Positions(self.boards[idx], self.move[idx], self.self_elo[idx], self.oppo_elo[idx],
                         self.game_ts[idx], [self.legal[i] for i in idx])


def _base_seconds(tc):
    try:
        return int(str(tc).split("+")[0])
    except ValueError:
        return None


def read_games(pgn_path, player, use_clock=True):
    """All of `player`'s positions in a PGN file, oldest first. The name match ignores case."""
    rows = []
    name = player.lower()
    with open(pgn_path, encoding="utf-8", errors="replace") as fh:
        while (game := chess.pgn.read_game(fh)) is not None:
            h = game.headers
            colors = [c for c, k in ((0, "White"), (1, "Black")) if h.get(k, "").lower() == name]
            if not colors:
                continue
            try:
                elo = (int(h["WhiteElo"]), int(h["BlackElo"]))
                date = h.get("UTCDate", h.get("Date", "")).replace("?", "01")
                ts = int(pd.Timestamp(f"{date} {h.get('UTCTime', h.get('Time', '00:00:00'))}").value // 10**9)
            except (KeyError, ValueError):
                continue
            nodes = list(game.mainline())
            if len(nodes) < 12:
                continue
            clocks = [n.clock() for n in nodes]
            base = _base_seconds(h.get("TimeControl"))
            if use_clock and (base is None or any(c is None for c in clocks)):
                continue
            board, hist, last = game.board(), [], [base, base]
            for ply, node in enumerate(nodes):
                if ply >= 300:
                    break
                hist.append(_encode(board))
                color = ply % 2
                ok_clock = not use_clock or (last[0] >= 30 and last[1] >= 30)
                if color in colors and ply >= 10 and ok_clock:
                    idx = _uci_index(node.move, color == 0)
                    if idx is not None:
                        h8 = hist[-8:]
                        h8 = [h8[0]] * (8 - len(h8)) + h8
                        rows.append((ts, ply, np.stack(h8), idx, elo[color], elo[1 - color], legal_indices(board)))
                board.push(node.move)
                if use_clock:
                    last[color] = clocks[ply]
    if not rows:
        raise ValueError(f"no usable positions for player {player!r}: check the name, that games have "
                         "WhiteElo/BlackElo, and for games without clock times use --no-clock (use_clock=False)")
    rows.sort(key=lambda r: (r[0], r[1]))
    return Positions(boards=np.stack([r[2] for r in rows]).astype(np.int8),
                     move=np.array([r[3] for r in rows], np.int64),
                     self_elo=np.array([r[4] for r in rows], np.int64),
                     oppo_elo=np.array([r[5] for r in rows], np.int64),
                     game_ts=np.array([r[0] for r in rows], np.int64),
                     legal=[r[6] for r in rows])


def split_recent(pos, n_test=2048):
    """Evaluation split used for the README results: the last `n_test` positions are the test set; the
    training set is every position from games that started before the first test game."""
    q0 = len(pos) - n_test
    if q0 <= 0:
        raise ValueError("not enough positions for a test set")
    train = np.where(pos.game_ts < pos.game_ts[q0])[0]
    return pos.take(train), pos.take(np.arange(q0, len(pos)))
