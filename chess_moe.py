#!/usr/bin/env python3
"""
Chess MoE — 31M active / 902M total, SF19+LC0+PGN mixed pretraining,
AlphaZero-style self-play RL (batched MCTS), UCI play, optional ONNX export.

Presets:
    debug              tiny (pipeline testing)
    dense30m           65M dense, no MoE
    moe256             67M active / 457M total / 6.9x sparsity
    moe1000_30a_2b     30M active / 2.09B total / 71x sparsity (TPU v5e-8)
    moe1000_30a_sub1b  31.4M active / 902M total / 28.7x sparsity  ← DEFAULT

Install:
    pip install datasets python-chess onnx onnxruntime

Stages:
    pretrain    supervised on SF+LC0+PGN+SF19 mix
    rl          AlphaZero-style self-play with batched PUCT MCTS
    play        UCI protocol OR self-play PGN generation
    all         pretrain → rl → optional export

Auto-resume:
    If args.ckpt is missing in /kaggle/working/, the script copies the newest
    matching checkpoint from /kaggle/input/*/ into /kaggle/working/.
    Save Version → new session → re-run same command resumes automatically.

T4 16 GB note:
    moe1000_30a_sub1b has 902M total params (~7.2 GB AdamW state).
    Use --batch-size 64 on T4 16 GB (or --preset moe256 --batch-size 128).
    L4 24 GB / TPU v5e-8 can use 256 per chip (--xla-spawn for 8 chips).
"""

import argparse
import glob
import io
import math
import os
import random
import shutil
import sys
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, IterableDataset

try:
    import torch_xla.core.xla_model as xm
    HAS_XLA = True
except ImportError:
    HAS_XLA = False

torch.backends.cudnn.benchmark = True


# ============================================================
# 1. LC0 MOVE TABLE & BOARD ENCODERS
# ============================================================

def build_lc0_uci_table():
    moves = []
    for sq in range(64):
        r, c = divmod(sq, 8)
        for dr, dc in [(-1, 0), (-1, 1), (0, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]:
            for dist in range(1, 8):
                nr, nc = r + dr * dist, c + dc * dist
                if 0 <= nr < 8 and 0 <= nc < 8:
                    uci = chess.square_name(sq) + chess.square_name(nr * 8 + nc)
                    moves.append(uci)
                    if r == 6 and nr == 7 and abs(dc) <= 1:
                        moves.append(uci + "q")
    for sq in range(64):
        r, c = divmod(sq, 8)
        for dr, dc in [(-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 8:
                moves.append(chess.square_name(sq) + chess.square_name(nr * 8 + nc))
    for col in range(8):
        from_sq = 6 * 8 + col
        for dc in (-1, 0, 1):
            to_col = col + dc
            if 0 <= to_col < 8:
                base = chess.square_name(from_sq) + chess.square_name(7 * 8 + to_col)
                for p in ("n", "b", "r"):
                    moves.append(base + p)
    seen = {}
    for m in moves:
        if m not in seen:
            seen[m] = len(seen)
    return seen


LC0_UCI_TO_IDX = build_lc0_uci_table()
PIECE_ORDER = [
    (chess.PAWN, True), (chess.KNIGHT, True), (chess.BISHOP, True),
    (chess.ROOK, True), (chess.QUEEN, True), (chess.KING, True),
    (chess.PAWN, False), (chess.KNIGHT, False), (chess.BISHOP, False),
    (chess.ROOK, False), (chess.QUEEN, False), (chess.KING, False),
]


def mirror_uci_for_black(u):
    p = u[4:] if len(u) > 4 else ""
    return f"{u[0]}{9 - int(u[1])}{u[2]}{9 - int(u[3])}{p}"


def flip_uci_horizontal(u):
    files = "abcdefgh"
    p = u[4:] if len(u) > 4 else ""
    return f"{files[7 - files.index(u[0])]}{u[1]}{files[7 - files.index(u[2])]}{u[3]}{p}"


def cp_to_wdl(cp):
    cp = max(-2000.0, min(2000.0, cp))
    w = 1.0 / (1.0 + math.exp(-(cp - 111.0) / 38.0))
    l = 1.0 / (1.0 + math.exp(-(-cp - 111.0) / 38.0))
    d = max(0.0, 1.0 - w - l)
    v = np.array([w, d, l], dtype=np.float32)
    return v / (v.sum() + 1e-6)


def _lookup_uci(u):
    i = LC0_UCI_TO_IDX.get(u)
    if i is not None:
        return i
    if len(u) == 4 and u[1] in "27" and u[3] in "18":
        return LC0_UCI_TO_IDX.get(u + "q")
    return None


def _encode_12(board):
    p = np.zeros((12, 8, 8), dtype=np.float32)
    for i, (pt, col) in enumerate(PIECE_ORDER):
        for sq in board.pieces(pt, chess.WHITE if col else chess.BLACK):
            r, c = divmod(sq, 8)
            p[i, r, c] = 1.0
    return p


def boards_to_lc0_planes(boards_newest, mirror_lr=False):
    if not boards_newest:
        raise ValueError("empty history")
    cur = boards_newest[0]
    is_black = (cur.turn == chess.BLACK)

    def _xf(b):
        b = b.mirror() if is_black else b.copy(stack=False)
        if mirror_lr:
            b = b.transform(chess.flip_horizontal)
        return b

    planes = np.zeros((112, 8, 8), dtype=np.float32)
    for h in range(8):
        b = boards_newest[h] if h < len(boards_newest) else boards_newest[-1]
        planes[h * 13: h * 13 + 12] = _encode_12(_xf(b))
    c = _xf(cur)
    planes[104] = float(c.has_queenside_castling_rights(chess.WHITE))
    planes[105] = float(c.has_kingside_castling_rights(chess.WHITE))
    planes[106] = float(c.has_queenside_castling_rights(chess.BLACK))
    planes[107] = float(c.has_kingside_castling_rights(chess.BLACK))
    planes[108] = 1.0 if is_black else 0.0
    planes[109] = min(1.0, float(c.halfmove_clock) / 100.0)
    planes[111] = 1.0
    return planes


def fen_to_lc0_planes(board, mirror_lr=False):
    return boards_to_lc0_planes([board], mirror_lr=mirror_lr)


def legal_move_mask(board, mirror_lr=False):
    mask = np.zeros(1858, dtype=np.float32)
    is_black = (board.turn == chess.BLACK)
    for mv in board.legal_moves:
        u = mv.uci()
        if is_black:
            u = mirror_uci_for_black(u)
        if mirror_lr:
            u = flip_uci_horizontal(u)
        i = _lookup_uci(u)
        if i is not None and i < 1858:
            mask[i] = 1.0
    return mask


# ============================================================
# 2. DATASETS
# ============================================================

class LichessEvalDataset(IterableDataset):
    def __init__(self, split="train", shuffle_buffer=5000, seed=42):
        super().__init__()
        self.split, self.shuffle_buffer, self.seed = split, shuffle_buffer, seed

    def __iter__(self):
        rng = random.Random(self.seed + os.getpid())
        ds = load_dataset("Lichess/chess-position-evaluations",
                          split=self.split, streaming=True)
        ds = ds.shuffle(seed=rng.randint(0, 10**6), buffer_size=self.shuffle_buffer)
        for row in ds:
            try:
                fen = row["fen"]
                line = (row.get("line") or "").split()
                if not line:
                    continue
                b = chess.Board(fen)
                is_b = (b.turn == chess.BLACK)
                can_c = (b.has_castling_rights(chess.WHITE)
                         or b.has_castling_rights(chess.BLACK))
                m = (not can_c) and (rng.random() < 0.5)
                mate, cp = row.get("mate"), row.get("cp")
                if mate is not None:
                    cpv = 1500.0 if int(mate) > 0 else -1500.0
                elif cp is not None:
                    cpv = float(cp)
                else:
                    continue
                if is_b:
                    cpv = -cpv
                wdl = cp_to_wdl(cpv)
                u = line[0]
                if is_b:
                    u = mirror_uci_for_black(u)
                if m:
                    u = flip_uci_horizontal(u)
                idx = _lookup_uci(u)
                mask = legal_move_mask(b, m)
                if idx is None or idx >= 1858 or mask[idx] < 0.5:
                    continue
                pol = np.zeros(1858, dtype=np.float32)
                pol[idx] = 1.0
                n = float(mask.sum())
                if n > 1:
                    pol[mask > 0.5] += 0.02 / (n - 1.0)
                pol /= pol.sum()
                planes = fen_to_lc0_planes(b, m)
                ep = max(5.0, 85.0 - b.ply())
                yield (torch.from_numpy(planes), torch.from_numpy(pol),
                       torch.from_numpy(wdl), torch.tensor([ep]),
                       torch.from_numpy(mask))
            except Exception:
                continue


class LC0Test91Dataset(IterableDataset):
    def __init__(self, split="train", shuffle_buffer=5000, seed=42):
        super().__init__()
        self.split, self.shuffle_buffer, self.seed = split, shuffle_buffer, seed

    @staticmethod
    def _parse_visits(v):
        if v is None:
            return None
        if isinstance(v, dict):
            return list(v.items())
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple)) and len(v[0]) == 2:
            return list(v)
        return None

    @staticmethod
    def _wdl(row, is_b):
        for keys in (("root_q", "root_d", "root_m"), ("win", "draw", "loss")):
            if all(k in row and row[k] is not None for k in keys):
                try:
                    v = np.array([float(row[k]) for k in keys], dtype=np.float64)
                except (TypeError, ValueError):
                    continue
                if v.sum() > 1e-8:
                    return (v / v.sum()).astype(np.float32)
        for k in ("root_q/d/m", "win/draw/loss"):
            v = row.get(k)
            if isinstance(v, (list, tuple)) and len(v) == 3:
                try:
                    v = np.array([float(x) for x in v], dtype=np.float64)
                except (TypeError, ValueError):
                    continue
                if v.sum() > 1e-8:
                    return (v / v.sum()).astype(np.float32)
        cp = row.get("cp")
        if cp is not None:
            try:
                cpv = float(cp)
            except (TypeError, ValueError):
                return None
            return cp_to_wdl(-cpv if is_b else cpv)
        return None

    def __iter__(self):
        rng = random.Random(self.seed + os.getpid())
        ds = load_dataset("Maxlegrec/test91-data", split=self.split, streaming=True)
        ds = ds.shuffle(seed=rng.randint(0, 10**6), buffer_size=self.shuffle_buffer)
        for row in ds:
            try:
                fen = row.get("fen")
                if not fen:
                    continue
                b = chess.Board(fen)
                is_b = (b.turn == chess.BLACK)
                can_c = (b.has_castling_rights(chess.WHITE)
                         or b.has_castling_rights(chess.BLACK))
                m = (not can_c) and (rng.random() < 0.5)
                mask = legal_move_mask(b, m)
                pol = np.zeros(1858, dtype=np.float32)
                ok = False
                pairs = self._parse_visits(row.get("visits"))
                if pairs is not None:
                    for mv, cnt in pairs:
                        try:
                            cnt = float(cnt)
                        except (TypeError, ValueError):
                            continue
                        if cnt <= 0:
                            continue
                        u = mv if isinstance(mv, str) else str(mv)
                        if is_b:
                            u = mirror_uci_for_black(u)
                        if m:
                            u = flip_uci_horizontal(u)
                        i = _lookup_uci(u)
                        if i is not None and i < 1858 and mask[i] > 0.5:
                            pol[i] += cnt
                            ok = True
                if not ok:
                    for k in ("best_move", "played_move"):
                        mv = row.get(k)
                        if mv is None:
                            continue
                        u = mv if isinstance(mv, str) else str(mv)
                        if len(u) < 4:
                            continue
                        if is_b:
                            u = mirror_uci_for_black(u)
                        if m:
                            u = flip_uci_horizontal(u)
                        i = _lookup_uci(u)
                        if i is not None and i < 1858 and mask[i] > 0.5:
                            pol[i] = 1.0
                            ok = True
                            break
                if not ok:
                    continue
                pol *= mask
                s = pol.sum()
                if s < 1e-6:
                    continue
                pol /= s
                wdl = self._wdl(row, is_b)
                if wdl is None:
                    continue
                planes = fen_to_lc0_planes(b, m)
                pl = row.get("plies_left")
                try:
                    ep = float(pl) if pl is not None else max(5.0, 85.0 - b.ply())
                except (TypeError, ValueError):
                    ep = max(5.0, 85.0 - b.ply())
                yield (torch.from_numpy(planes), torch.from_numpy(pol),
                       torch.from_numpy(wdl.astype(np.float32)),
                       torch.tensor([ep]), torch.from_numpy(mask))
            except Exception:
                continue


class SF19DeepDataset(IterableDataset):
    def __init__(self, dataset_name="thomas-schweich/pawn-stockfish-100m",
                 split="train", shuffle_buffer=5000, seed=42):
        super().__init__()
        self.dataset_name, self.split = dataset_name, split
        self.shuffle_buffer, self.seed = shuffle_buffer, seed

    def __iter__(self):
        rng = random.Random(self.seed + os.getpid())
        try:
            ds = load_dataset(self.dataset_name, split=self.split, streaming=True)
        except Exception:
            ds = load_dataset("avewright/chess-positions-lichess-sf",
                              split=self.split, streaming=True)
        ds = ds.shuffle(seed=rng.randint(0, 10**6), buffer_size=self.shuffle_buffer)
        for row in ds:
            try:
                fen = row.get("fen")
                if not fen:
                    continue
                b = chess.Board(fen)
                is_b = (b.turn == chess.BLACK)
                can_c = (b.has_castling_rights(chess.WHITE)
                         or b.has_castling_rights(chess.BLACK))
                m = (not can_c) and (rng.random() < 0.5)
                mask = legal_move_mask(b, m)
                pol = np.zeros(1858, dtype=np.float32)
                ok = False
                for key in ("best_move", "move", "pv", "line"):
                    mv = row.get(key)
                    if not mv:
                        continue
                    s = str(mv).strip()
                    uci = s.split()[0] if " " in s else s
                    if len(uci) < 4:
                        continue
                    if is_b:
                        uci = mirror_uci_for_black(uci)
                    if m:
                        uci = flip_uci_horizontal(uci)
                    idx = _lookup_uci(uci)
                    if idx is not None and idx < 1858 and mask[idx] > 0.5:
                        pol[idx] = 1.0
                        ok = True
                        break
                if not ok:
                    continue
                n = float(mask.sum())
                if n > 1:
                    pol[mask > 0.5] += 0.02 / (n - 1.0)
                pol /= pol.sum()
                cp = row.get("cp")
                mate = row.get("mate")
                if mate is not None:
                    cpv = 1500.0 if int(mate) > 0 else -1500.0
                elif cp is not None:
                    cpv = float(cp)
                else:
                    continue
                if is_b:
                    cpv = -cpv
                wdl = cp_to_wdl(cpv)
                planes = fen_to_lc0_planes(b, m)
                ep = max(5.0, 85.0 - b.ply())
                yield (torch.from_numpy(planes), torch.from_numpy(pol),
                       torch.from_numpy(wdl), torch.tensor([ep]),
                       torch.from_numpy(mask))
            except Exception:
                continue


class HFStreamingPGNChessDataset(IterableDataset):
    def __init__(self, dataset_name="Lichess/lichess_games", split="train",
                 shuffle_buffer=2000, seed=42, pgn_column="pgn", move_smooth=0.15):
        super().__init__()
        self.dataset_name, self.split = dataset_name, split
        self.shuffle_buffer, self.seed = shuffle_buffer, seed
        self.pgn_column, self.move_smooth = pgn_column, move_smooth

    @staticmethod
    def _result_wdl(r):
        if r == "1-0":
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if r == "0-1":
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def _process_game(self, game, rng):
        try:
            rwdl = self._result_wdl(game.headers.get("Result", "*"))
            b = game.board()
            hist = deque([b.copy(stack=False)], maxlen=8)
            for node in game.mainline():
                if node.move is None:
                    break
                is_b = (b.turn == chess.BLACK)
                can_c = (b.has_castling_rights(chess.WHITE)
                         or b.has_castling_rights(chess.BLACK))
                m = (not can_c) and (rng.random() < 0.5)
                planes = boards_to_lc0_planes(list(hist), m)
                mask = legal_move_mask(b, m)
                u = node.move.uci()
                if is_b:
                    u = mirror_uci_for_black(u)
                if m:
                    u = flip_uci_horizontal(u)
                i = _lookup_uci(u)
                if i is not None and i < 1858 and mask[i] > 0.5:
                    pol = np.zeros(1858, dtype=np.float32)
                    n = float(mask.sum())
                    if n <= 1:
                        pol[i] = 1.0
                    else:
                        pol[mask > 0.5] = self.move_smooth / (n - 1.0)
                        pol[i] = 1.0 - self.move_smooth
                    pol /= pol.sum()
                    wdl = rwdl.copy()
                    if is_b:
                        wdl = wdl[::-1].copy()
                    ep = float(max(5.0, 80.0 - b.ply()))
                    yield (torch.from_numpy(planes), torch.from_numpy(pol),
                           torch.from_numpy(wdl), torch.tensor([ep]),
                           torch.from_numpy(mask))
                b.push(node.move)
                hist.appendleft(b.copy(stack=False))
        except Exception:
            return

    def __iter__(self):
        rng = random.Random(self.seed + os.getpid())
        if os.path.exists(self.dataset_name):
            with open(self.dataset_name, "r") as f:
                while True:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    for s in self._process_game(game, rng):
                        yield s
            return
        ds = load_dataset(self.dataset_name, split=self.split, streaming=True)
        ds = ds.shuffle(seed=rng.randint(0, 10**6), buffer_size=self.shuffle_buffer)
        for row in ds:
            pgn = row.get(self.pgn_column)
            if not pgn:
                continue
            try:
                game = chess.pgn.read_game(io.StringIO(pgn))
                if game is None:
                    continue
                for s in self._process_game(game, rng):
                    yield s
            except Exception:
                continue


class MixedChessDataset(IterableDataset):
    def __init__(self, datasets, weights, seed=42):
        super().__init__()
        self.datasets, self.weights, self.seed = datasets, list(weights), seed

    def __iter__(self):
        rng = random.Random(self.seed + os.getpid())
        iters = [iter(d) for d in self.datasets]
        alive = [True] * len(iters)
        while any(alive):
            idxs = [i for i in range(len(iters)) if alive[i]]
            w = [self.weights[i] for i in idxs]
            i = rng.choices(idxs, weights=w)[0]
            try:
                yield next(iters[i])
            except StopIteration:
                alive[i] = False
            except Exception:
                continue


def build_dataset(args):
    if args.data == "sf":
        return LichessEvalDataset(seed=args.seed)
    if args.data == "lc0":
        return LC0Test91Dataset(seed=args.seed)
    if args.data == "pgn":
        return HFStreamingPGNChessDataset(
            dataset_name=args.pgn_dataset, pgn_column=args.pgn_column, seed=args.seed)
    if args.data == "sf19deep":
        return SF19DeepDataset(seed=args.seed)
    return MixedChessDataset(
        datasets=[
            LichessEvalDataset(seed=args.seed),
            LC0Test91Dataset(seed=args.seed + 1),
            HFStreamingPGNChessDataset(
                dataset_name=args.pgn_dataset,
                pgn_column=args.pgn_column, seed=args.seed + 2),
            SF19DeepDataset(seed=args.seed + 3),
        ],
        weights=[args.mix_sf, args.mix_lc0, args.mix_pgn, args.mix_sf19],
        seed=args.seed,
    )


# ============================================================
# 3. MODEL CONFIG
# ============================================================

@dataclass
class ChessMoEConfig:
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    smolgen_hidden: int = 128
    smolgen_gen_sz: int = 24
    dense_ffn_dim: int = 1536
    use_moe: bool = True
    num_experts: int = 64
    top_k: int = 4
    shared_expert_dim: int = 512
    routed_expert_dim: int = 128
    dense_layer_stride: int = 99
    moe_impl: str = "sparse"
    use_lowrank_router: bool = True
    router_rank: int = 128
    aux_balance_weight: float = 0.02
    aux_z_weight: float = 0.005
    expert_init_std: float = 0.02
    use_lowrank_policy: bool = True
    policy_rank: int = 256
    in_planes: int = 112
    policy_moves: int = 1858
    use_qat: bool = True

    @classmethod
    def from_preset(cls, name, **overrides):
        presets = {
            "debug": dict(
                d_model=256, n_layers=6, n_heads=8,
                dense_ffn_dim=384, shared_expert_dim=256,
                routed_expert_dim=128, num_experts=16, top_k=2,
                dense_layer_stride=3, smolgen_hidden=64, smolgen_gen_sz=16,
                router_rank=64, policy_rank=128,
            ),
            "dense30m": dict(
                d_model=512, n_layers=8, n_heads=8,
                dense_ffn_dim=1536, use_moe=False, dense_layer_stride=1,
                smolgen_hidden=128, smolgen_gen_sz=24,
            ),
            "moe256": dict(
                d_model=512, n_layers=8, n_heads=8, dense_ffn_dim=1536,
                shared_expert_dim=512, routed_expert_dim=128,
                num_experts=256, top_k=8, dense_layer_stride=99,
                aux_balance_weight=0.05, aux_z_weight=0.005,
                smolgen_hidden=128, smolgen_gen_sz=24,
                router_rank=128, policy_rank=256,
            ),
            "moe1000_30a_2b": dict(
                d_model=384, n_layers=8, n_heads=6,
                smolgen_hidden=32, smolgen_gen_sz=8, dense_ffn_dim=1536,
                shared_expert_dim=384, routed_expert_dim=224,
                num_experts=1000, top_k=6, dense_layer_stride=99,
                aux_balance_weight=0.10, aux_z_weight=0.005,
                expert_init_std=0.02, router_rank=64, policy_rank=128,
                moe_impl="sparse",
            ),
            # ---- DEFAULT: ~31.4M active / ~902M total / 28.7x sparsity ----
            "moe1000_30a_sub1b": dict(
                d_model=384, n_layers=8, n_heads=6,
                smolgen_hidden=32, smolgen_gen_sz=8, dense_ffn_dim=1536,
                shared_expert_dim=384, routed_expert_dim=96,
                num_experts=1000, top_k=16, dense_layer_stride=99,
                aux_balance_weight=0.10, aux_z_weight=0.005,
                expert_init_std=0.02, router_rank=64, policy_rank=128,
                moe_impl="sparse",
            ),
        }
        if name not in presets:
            raise ValueError(f"Unknown preset {name}. Options: {list(presets)}")
        d = dict(presets[name])
        d.update(overrides)
        return cls(**d)


# ============================================================
# 4. CORE LAYERS
# ============================================================

class Int8QATLinear(nn.Module):
    def __init__(self, in_f, out_f, bias=False, use_qat=True):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=bias)
        self.use_qat = use_qat
        self.w_scale = nn.Parameter(torch.ones(out_f, 1) * 0.05)

    def _init_scale(self):
        with torch.no_grad():
            self.w_scale.copy_(
                self.linear.weight.abs().amax(-1, keepdim=True).clamp(min=1e-5) / 127.0)

    def forward(self, x):
        if not self.use_qat:
            return self.linear(x)
        a_s = x.abs().amax(-1, keepdim=True).clamp(min=1e-6) / 127.0
        x_q = torch.clamp(torch.round(x / a_s), -127, 127)
        x_s = x + (x_q * a_s - x).detach()
        s = self.w_scale.abs().clamp(min=1e-6)
        w = self.linear.weight
        w_q = torch.clamp(torch.round(w / s), -127, 127) * s
        w_s = w + (w_q - w).detach()
        return F.linear(x_s, w_s, self.linear.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model, hidden_dim, use_qat=True):
        super().__init__()
        self.w1 = Int8QATLinear(d_model, hidden_dim, bias=False, use_qat=use_qat)
        self.w3 = Int8QATLinear(d_model, hidden_dim, bias=False, use_qat=use_qat)
        self.w2 = Int8QATLinear(hidden_dim, d_model, bias=False, use_qat=use_qat)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class FineGrainedChessMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.E = cfg.num_experts
        self.K = cfg.top_k
        self.shared_expert = SwiGLUFFN(cfg.d_model, cfg.shared_expert_dim,
                                        use_qat=cfg.use_qat)
        self.w1 = nn.Parameter(torch.empty(cfg.num_experts, cfg.d_model, cfg.routed_expert_dim))
        self.w3 = nn.Parameter(torch.empty(cfg.num_experts, cfg.d_model, cfg.routed_expert_dim))
        self.w2 = nn.Parameter(torch.empty(cfg.num_experts, cfg.routed_expert_dim, cfg.d_model))
        nn.init.normal_(self.w1, std=cfg.expert_init_std)
        nn.init.normal_(self.w3, std=cfg.expert_init_std)
        nn.init.normal_(self.w2, std=cfg.expert_init_std)
        router_in = cfg.d_model * 2
        if cfg.use_lowrank_router:
            self.router_down = nn.Linear(router_in, cfg.router_rank, bias=False)
            self.router_up = nn.Linear(cfg.router_rank, cfg.num_experts, bias=True)
            nn.init.normal_(self.router_up.bias, std=0.01)
        else:
            self.router = nn.Linear(router_in, cfg.num_experts, bias=True)
            nn.init.normal_(self.router.bias, std=0.01)
        self.use_lowrank_router = cfg.use_lowrank_router
        self.register_buffer("expert_load_ema", torch.zeros(cfg.num_experts), persistent=False)
        self.register_buffer("expert_load_steps", torch.tensor(0), persistent=False)

    def _qat(self, t, dim):
        if not self.cfg.use_qat:
            return t
        s = t.abs().amax(dim=dim, keepdim=True).clamp(min=1e-6) / 127.0
        tq = torch.clamp(torch.round(t / s), -127, 127) * s
        return t + (tq - t).detach()

    def _router_logits(self, x, ctx):
        inp = torch.cat([x, ctx], dim=-1)
        if self.use_lowrank_router:
            return self.router_up(F.silu(self.router_down(inp))).float()
        return self.router(inp).float()

    def forward(self, x, record_stats=False):
        B, N, D = x.shape
        T, K, E = B * N, self.K, self.E
        shared_out = self.shared_expert(x)
        ctx = x.mean(dim=1, keepdim=True).expand(-1, N, -1)
        logits = self._router_logits(x, ctx)
        z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, K, dim=-1)
        topk_w = topk_vals / (topk_vals.sum(-1, keepdim=True) + 1e-6)
        one_hot = F.one_hot(topk_idx, E).float()
        frac_routed = one_hot.sum(dim=(0, 1, 2)) / (T * K)
        mean_prob = probs.mean(dim=(0, 1))
        balance_loss = E * (frac_routed * mean_prob).sum()
        aux_loss = self.cfg.aux_balance_weight * balance_loss + self.cfg.aux_z_weight * z_loss
        x_q = self._qat(x, -1)
        w1_q = self._qat(self.w1, (-2, -1))
        w3_q = self._qat(self.w3, (-2, -1))
        w2_q = self._qat(self.w2, (-2, -1))
        if self.cfg.moe_impl == "naive" or E <= 32:
            dispatch = torch.zeros(B, N, E, device=x.device, dtype=x.dtype)
            dispatch.scatter_(-1, topk_idx, topk_w.to(x.dtype))
            xf = x_q.flatten(0, 1)
            h1 = torch.einsum("td,edh->teh", xf, w1_q)
            h3 = torch.einsum("td,edh->teh", xf, w3_q)
            h = F.silu(h1) * h3
            out = torch.einsum("teh,ehd,te->td", h, w2_q, dispatch.flatten(0, 1))
            expert_out = out.reshape(B, N, D)
        else:
            expert_out = self._sparse_dispatch(x_q, w1_q, w2_q, w3_q, topk_idx, topk_w)
        if record_stats:
            with torch.no_grad():
                self.expert_load_ema.mul_(0.99).add_(
                    0.01 * frac_routed.to(self.expert_load_ema.dtype))
                self.expert_load_steps += 1
        return shared_out + expert_out, aux_loss

    def _sparse_dispatch(self, x_q, w1_q, w2_q, w3_q, topk_idx, topk_w):
        B, N, D = x_q.shape
        T, K = B * N, self.K
        x_flat = x_q.reshape(T, D)
        idx_flat = topk_idx.reshape(T, K)
        w_flat = topk_w.reshape(T, K).to(x_q.dtype)
        x_rep = x_flat.unsqueeze(1).expand(-1, K, -1).reshape(T * K, D)
        idx_all = idx_flat.reshape(T * K)
        w_all = w_flat.reshape(T * K, 1)
        order = torch.argsort(idx_all)
        sorted_experts = idx_all[order]
        sorted_x = x_rep[order]
        sorted_w = w_all[order]
        change = torch.ones(T * K, dtype=torch.bool, device=x_q.device)
        change[1:] = sorted_experts[:-1] != sorted_experts[1:]
        starts = torch.nonzero(change, as_tuple=False).squeeze(-1)
        ends = torch.cat([starts[1:], torch.tensor([T * K], device=x_q.device)])
        active = sorted_experts[starts]
        sorted_out = self._grouped_ffn(sorted_x, active, starts, ends, w1_q, w2_q, w3_q) * sorted_w
        out_flat = torch.zeros(T, D, device=x_q.device, dtype=sorted_out.dtype)
        out_flat.index_add_(0, order // K, sorted_out)
        return out_flat.reshape(B, N, D)

    @staticmethod
    def _grouped_ffn(x, active, starts, ends, w1, w2, w3):
        output = torch.empty_like(x)
        for i in range(active.shape[0]):
            e = active[i].item()
            s = starts[i].item()
            en = ends[i].item()
            tok = x[s:en]
            h = F.silu(tok @ w1[e]) * (tok @ w3[e])
            output[s:en] = h @ w2[e]
        return output

    def expert_stats(self):
        if self.expert_load_steps == 0:
            return None
        load = self.expert_load_ema.cpu().numpy()
        return {"min": float(load.min()), "max": float(load.max()),
                "mean": float(load.mean()),
                "dead": int((load < 1e-4).sum()),
                "active": int((load > 1e-3).sum())}


class SmolgenAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.qkv = Int8QATLinear(cfg.d_model, 3 * cfg.d_model, bias=False, use_qat=cfg.use_qat)
        self.out_proj = Int8QATLinear(cfg.d_model, cfg.d_model, bias=False, use_qat=cfg.use_qat)
        self.smolgen_compress = Int8QATLinear(cfg.d_model, cfg.smolgen_gen_sz,
                                               bias=False, use_qat=cfg.use_qat)
        self.smolgen_dense1 = Int8QATLinear(64 * cfg.smolgen_gen_sz, cfg.smolgen_hidden,
                                             bias=True, use_qat=cfg.use_qat)
        self.smolgen_norm1 = RMSNorm(cfg.smolgen_hidden)
        self.smolgen_dense2 = Int8QATLinear(cfg.smolgen_hidden, cfg.n_heads * 64 * 64,
                                             bias=True, use_qat=cfg.use_qat)
        self.rel_pos_bias = nn.Parameter(torch.zeros(cfg.n_heads, 64, 64))

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.d_head)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        sg = self.smolgen_compress(x).reshape(B, -1)
        sg = self.smolgen_dense1(sg)
        sg = self.smolgen_norm1(F.silu(sg))
        smol = self.smolgen_dense2(sg).view(B, self.n_heads, 64, 64)
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_head))
        attn = F.softmax(attn + smol + self.rel_pos_bias.unsqueeze(0), dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)


class ChessTransformerBlock(nn.Module):
    def __init__(self, cfg, is_moe):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = SmolgenAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.is_moe = is_moe and cfg.use_moe
        self.ffn = (FineGrainedChessMoE(cfg) if self.is_moe
                    else SwiGLUFFN(cfg.d_model, cfg.dense_ffn_dim, use_qat=cfg.use_qat))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        if self.is_moe:
            out, aux = self.ffn(self.norm2(x))
            return x + out, aux
        return x + self.ffn(self.norm2(x)), x.new_zeros(())


class Lc0ChessMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.input_proj = Int8QATLinear(cfg.in_planes, cfg.d_model,
                                         bias=True, use_qat=cfg.use_qat)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, cfg.d_model) * 0.02)
        self.input_norm = RMSNorm(cfg.d_model)
        self.blocks = nn.ModuleList([
            ChessTransformerBlock(cfg, is_moe=(i % cfg.dense_layer_stride != 0))
            for i in range(cfg.n_layers)
        ])
        self.final_norm = RMSNorm(cfg.d_model)
        self.policy_from = Int8QATLinear(cfg.d_model, cfg.d_model,
                                          bias=False, use_qat=cfg.use_qat)
        self.policy_to = Int8QATLinear(cfg.d_model, cfg.d_model,
                                        bias=False, use_qat=cfg.use_qat)
        if cfg.use_lowrank_policy:
            self.policy_down = nn.Linear(64 * 64, cfg.policy_rank, bias=False)
            self.policy_up = nn.Linear(cfg.policy_rank, cfg.policy_moves, bias=True)
        else:
            self.policy_map = nn.Linear(64 * 64, cfg.policy_moves, bias=True)
        self.value_proj = Int8QATLinear(cfg.d_model, 128, bias=True, use_qat=cfg.use_qat)
        self.value_out = nn.Linear(64 * 128, 3)
        self.mlh_proj = Int8QATLinear(cfg.d_model, 32, bias=True, use_qat=cfg.use_qat)
        self.mlh_out = nn.Linear(64 * 32, 1)
        for m in self.modules():
            if isinstance(m, Int8QATLinear):
                m._init_scale()

    def forward(self, planes):
        B = planes.shape[0]
        tokens = planes.flatten(2).transpose(1, 2)
        x = self.input_norm(self.input_proj(tokens) + self.pos_embed)
        total_aux = x.new_zeros(())
        for block in self.blocks:
            x, aux = block(x)
            total_aux = total_aux + aux
        x = self.final_norm(x)
        from_to = (self.policy_from(x) @ self.policy_to(x).transpose(-2, -1)) / math.sqrt(self.cfg.d_model)
        ft = from_to.reshape(B, 64 * 64)
        if self.cfg.use_lowrank_policy:
            policy_logits = self.policy_up(F.silu(self.policy_down(ft)))
        else:
            policy_logits = self.policy_map(ft)
        wdl_logits = self.value_out(F.mish(self.value_proj(x)).reshape(B, 64 * 128))
        mlh_pred = F.softplus(self.mlh_out(F.mish(self.mlh_proj(x)).reshape(B, 64 * 32)))
        return policy_logits, wdl_logits, mlh_pred, total_aux

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        inactive = 0
        for m in self.modules():
            if isinstance(m, FineGrainedChessMoE):
                routed = m.w1.numel() + m.w3.numel() + m.w2.numel()
                inactive += int(routed * (1.0 - m.K / m.E))
        return total - inactive, total

    def log_expert_stats(self):
        for i, block in enumerate(self.blocks):
            if isinstance(block.ffn, FineGrainedChessMoE):
                s = block.ffn.expert_stats()
                if s:
                    print(f"  L{i}: E={block.ffn.E} K={block.ffn.K} "
                          f"dead={s['dead']} active={s['active']} "
                          f"min={s['min']:.4f} max={s['max']:.4f}")


def enable_qat(model, enable):
    for m in model.modules():
        if isinstance(m, (Int8QATLinear, FineGrainedChessMoE)):
            m.use_qat = enable


# ============================================================
# 5. MCTS — virtual loss + FPU + TT + tree reuse + syzygy + book
# ============================================================

class TranspositionTable:
    def __init__(self, max_size=500000):
        self.cache = {}
        self.order = deque()
        self.max_size = max_size

    def get(self, fen):
        return self.cache.get(fen)

    def put(self, fen, pol, wdl):
        if fen in self.cache:
            return
        if len(self.order) >= self.max_size:
            old = self.order.popleft()
            self.cache.pop(old, None)
        self.cache[fen] = (pol, wdl)
        self.order.append(fen)


class MCTSNode:
    __slots__ = ("parent", "move", "P", "N", "W", "children", "expanded",
                 "terminal", "terminal_value", "board", "hist",
                 "legal_moves", "legal_mask", "_pending",
                 "cached_pol", "cached_wdl")

    def __init__(self, parent, move, P=0.0):
        self.parent = parent
        self.move = move
        self.P = P
        self.N = 0
        self.W = 0.0
        self.children = []
        self.expanded = False
        self.terminal = False
        self.terminal_value = 0.0
        self.board = None
        self.hist = None
        self.legal_moves = None
        self.legal_mask = None
        self._pending = 0
        self.cached_pol = None
        self.cached_wdl = None


def _virtual_loss_select(node, c_puct, vl_weight=1.0, fpu=-0.25):
    best, best_score = None, -1e9
    sn = math.sqrt(node.N + 1.0)
    parent_v = 0.0 if node.N == 0 else node.W / node.N
    for child in node.children:
        if child.N == 0:
            q = parent_v + fpu
        else:
            q = -child.W / child.N
            q -= vl_weight / (child.N + 1)
        n_eff = child.N + child._pending
        score = q + c_puct * child.P * sn / (1.0 + n_eff)
        if score > best_score:
            best_score, best = score, child
    return best


def _probe_tb(board, syzygy):
    if syzygy is None:
        return None
    try:
        if board.piece_count() <= 7:
            wdl = syzygy.probe_wdl(board)
            return [-1.0, -0.5, 0.0, 0.5, 1.0][wdl + 2]
    except Exception:
        pass
    return None


def _book_move(board, book):
    if book is None:
        return None
    try:
        return book.get_move(board)
    except Exception:
        return None


def _expand_leaf(leaf, add_noise=False, np_rng=None):
    if leaf.expanded:
        return
    if leaf.legal_moves is None:
        leaf.legal_moves = list(leaf.board.legal_moves)
        leaf.legal_mask = legal_move_mask(leaf.board, mirror_lr=False)
    if not leaf.legal_moves:
        leaf.terminal = True
        leaf.terminal_value = -1.0 if leaf.board.is_checkmate() else 0.0
        leaf.expanded = True
        return
    mask = leaf.legal_mask
    lg = np.where(mask > 0.5, leaf.cached_pol, -1e4)
    lg = lg - lg.max()
    p = np.exp(lg)
    p = p / (p.sum() + 1e-8)
    is_b = leaf.board.turn == chess.BLACK
    mp = []
    for mv in leaf.legal_moves:
        u = mv.uci()
        if is_b:
            u = mirror_uci_for_black(u)
        idx = _lookup_uci(u)
        mp.append(p[idx] if idx is not None else 0.0)
    mp = np.asarray(mp, dtype=np.float64)
    s = mp.sum()
    mp = mp / s if s > 1e-8 else np.ones(len(mp)) / len(mp)
    if add_noise and leaf.parent is None and len(mp) > 1 and np_rng is not None:
        noise = np_rng.dirichlet(np.full(len(mp), 0.3))
        mp = 0.75 * mp + 0.25 * noise
    children = []
    for mv, pr in zip(leaf.legal_moves, mp):
        if pr <= 1e-8:
            continue
        c = MCTSNode(leaf, mv, P=float(pr))
        c.board = leaf.board.copy()
        c.board.push(mv)
        c.hist = (c.board,) + leaf.hist[:7]
        if c.board.is_game_over(claim_draw=True) or not list(c.board.legal_moves):
            c.terminal = True
            c.terminal_value = -1.0 if c.board.is_checkmate() else 0.0
            c.expanded = True
        children.append(c)
    leaf.children = children
    leaf.expanded = True


def mcts_batch_deep(model, device, roots, n_sims, c_puct=1.5,
                    add_noise=False, np_rng=None, is_tpu=False,
                    tt=None, syzygy=None, book=None, contempt=0.0):
    for wave in range(n_sims):
        selections = []
        for root in roots:
            if root.terminal:
                selections.append((root, [root], True))
                continue
            path = []
            node = root
            while node.expanded and not node.terminal:
                path.append(node)
                child = _virtual_loss_select(node, c_puct)
                if child is None:
                    break
                child._pending += 1
                node = child
            path.append(node)
            selections.append((node, path, node.terminal))

        need_eval = [(i, leaf) for i, (leaf, _, t) in enumerate(selections)
                     if not t and leaf.cached_pol is None]
        if need_eval:
            planes = torch.from_numpy(np.stack([
                boards_to_lc0_planes(leaf.hist, mirror_lr=False)
                for _, leaf in need_eval
            ])).to(device)
            if tt is not None:
                still = []
                for k, (i, leaf) in enumerate(need_eval):
                    cached = tt.get(leaf.board.fen())
                    if cached is not None:
                        leaf.cached_pol, leaf.cached_wdl = cached
                    else:
                        still.append((k, i, leaf))
                if still:
                    need_eval = [(i, leaf) for _, i, leaf in still]
                    planes = planes[[k for k, _, _ in still]]
                else:
                    need_eval = []
            if need_eval:
                with torch.no_grad():
                    pl, wdl, _, _ = model(planes)
                    wdl_p = F.softmax(wdl.float(), dim=-1)
                    vals = (wdl_p[:, 0] - wdl_p[:, 2]).cpu().numpy()
                    if contempt != 0.0:
                        vals = vals - contempt * wdl_p[:, 1].cpu().numpy()
                    pl_np = pl.float().cpu().numpy()
                    wdl_np = wdl_p.cpu().numpy()
                if is_tpu:
                    xm.mark_step()
                for k, (i, leaf) in enumerate(need_eval):
                    leaf.cached_pol = pl_np[k]
                    leaf.cached_wdl = wdl_np[k]
                    if tt is not None:
                        tt.put(leaf.board.fen(), pl_np[k], wdl_np[k])

        for i, (leaf, path, is_term) in enumerate(selections):
            for n in path[:-1]:
                n._pending = max(0, n._pending - 1)
            if is_term:
                v = leaf.terminal_value
            else:
                tb_v = _probe_tb(leaf.board, syzygy)
                if tb_v is not None:
                    v = tb_v
                elif leaf.cached_pol is None:
                    continue
                else:
                    if not leaf.expanded:
                        _expand_leaf(leaf, add_noise=(add_noise and wave == 0),
                                     np_rng=np_rng)
                    v = float(leaf.cached_wdl[0] - leaf.cached_wdl[2])
                    if contempt != 0.0:
                        v -= contempt * float(leaf.cached_wdl[1])
            for n in reversed(path):
                n.N += 1
                n.W += v
                v = -v


class SearchState:
    def __init__(self):
        self.root = None
        self.tt = TranspositionTable(max_size=500000)

    def advance(self, move):
        if self.root is None or not self.root.children:
            self.root = None
            return
        for c in self.root.children:
            if c.move == move:
                c.parent = None
                c.P = 1.0
                self.root = c
                return
        self.root = None


def infer_best_move(model, board, n_sims=1024, c_puct=1.5,
                    temperature=0.0, state=None, syzygy=None,
                    book=None, contempt=0.0, device=None, is_tpu=False):
    state = state or SearchState()
    if book is not None and board.ply() < 12:
        mv = _book_move(board, book)
        if mv is not None:
            return mv
    if state.root is not None and state.root.board.fen() == board.fen():
        root = state.root
    else:
        root = MCTSNode(None, None, P=1.0)
        root.board = board.copy()
        hist = [board.copy(stack=False)]
        b2 = board.copy(stack=False)
        for _ in range(7):
            if b2.move_stack:
                b2.pop()
                hist.append(b2.copy(stack=False))
            else:
                break
        root.hist = tuple(hist)
        root.legal_moves = list(board.legal_moves)
        root.legal_mask = legal_move_mask(board, mirror_lr=False)
        if board.is_game_over(claim_draw=True) or not root.legal_moves:
            root.terminal = True
            root.terminal_value = -1.0 if board.is_checkmate() else 0.0
            root.expanded = True
        state.root = root
    mcts_batch_deep(model, device, [root], n_sims, c_puct,
                    add_noise=False, is_tpu=is_tpu, tt=state.tt,
                    syzygy=syzygy, book=book, contempt=contempt)
    if not root.children:
        return next(iter(board.legal_moves))
    visits = np.array([c.N for c in root.children], dtype=np.float64)
    if temperature <= 1e-4:
        best = int(np.argmax(visits))
    else:
        logits = np.log(visits + 1e-8) / temperature
        logits = logits - logits.max()
        p = np.exp(logits)
        p = p / p.sum()
        best = int(np.random.choice(len(p), p=p))
    return root.children[best].move


# ============================================================
# 6. TRAINING HELPERS
# ============================================================

def policy_temperature(step, total):
    p = min(1.0, step / max(1, total))
    return 1.5 - 0.7 * p


def sharpen_policy(pol_tgt, temp):
    if abs(temp - 1.0) < 1e-3:
        return pol_tgt
    return F.softmax(torch.log(pol_tgt.clamp(min=1e-8)) / temp, dim=-1)


def clamp_wdl(wdl_tgt):
    wdl_tgt = wdl_tgt.clamp(0.001, 0.998)
    return wdl_tgt / wdl_tgt.sum(dim=-1, keepdim=True)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if s.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.float(), alpha=1 - self.decay)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        for k, v in sd.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.float())


def get_cosine_lr(step, total, base_lr, warmup, min_frac=0.1):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return base_lr * (min_frac + 0.5 * (1.0 - min_frac) * (1.0 + math.cos(math.pi * p)))


def _autocast_ctx(device, is_tpu, amp_dtype):
    if is_tpu:
        return torch.autocast(device_type="xla", dtype=amp_dtype)
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def pretrain(model, optimizer, loader, args, device, is_tpu, amp_dtype, scaler,
             ema=None, start_step=0):
    model.train()
    t0 = time.time()
    for idx, batch in enumerate(loader):
        step = start_step + idx
        if step >= args.steps:
            break
        lr_now = get_cosine_lr(step, args.steps, args.lr, args.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        planes, pol_tgt, wdl_tgt, mlh_tgt, legal_mask = batch
        planes = planes.to(device, non_blocking=True)
        pol_tgt = pol_tgt.to(device, non_blocking=True)
        wdl_tgt = wdl_tgt.to(device, non_blocking=True)
        mlh_tgt = mlh_tgt.to(device, non_blocking=True)
        legal_mask = legal_mask.to(device, non_blocking=True)
        T = policy_temperature(step, args.steps)
        pol_tgt = sharpen_policy(pol_tgt, T)
        wdl_tgt = clamp_wdl(wdl_tgt)
        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device, is_tpu, amp_dtype):
            pl, wl, ml, aux = model(planes)
            masked = pl.masked_fill(legal_mask < 0.5, -1e4)
            pol_tgt = pol_tgt * legal_mask
            pol_tgt = pol_tgt / (pol_tgt.sum(-1, keepdim=True) + 1e-6)
            loss_pol = F.kl_div(F.log_softmax(masked, -1), pol_tgt,
                                reduction="batchmean")
            loss_wdl = -(wdl_tgt * F.log_softmax(wl, -1)).sum(-1).mean()
            loss_mlh = F.huber_loss(ml, mlh_tgt, delta=20.0)
            loss = loss_pol + loss_wdl + 0.15 * loss_mlh + aux.mean()
        if is_tpu:
            loss.backward()
            xm.optimizer_step(optimizer)
            xm.mark_step()
        elif scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if ema is not None:
            raw = model.module if isinstance(model, nn.DataParallel) else model
            ema.update(raw)
        if step % 10 == 0:
            pos_s = ((idx + 1) * args.batch_size) / max(time.time() - t0, 1e-3)
            print(f"[Pre] {step:05d}/{args.steps} | lr={lr_now:.2e} "
                  f"| T={T:.2f} | loss={loss.item():.4f} "
                  f"(pol={loss_pol.item():.3f}, wdl={loss_wdl.item():.3f}) "
                  f"| {pos_s:.0f} pos/s")
        if (step + 1) % args.save_every == 0:
            raw = model.module if isinstance(model, nn.DataParallel) else model
            sd = {"stage": "pretrain", "step": step + 1,
                  "model": raw.state_dict(), "optimizer": optimizer.state_dict()}
            if ema is not None:
                sd["ema"] = ema.state_dict()
            torch.save(sd, args.ckpt)
            print(f"[Saved] step {step + 1} -> {args.ckpt}")
            if hasattr(raw, "log_expert_stats"):
                raw.log_expert_stats()
    raw = model.module if isinstance(model, nn.DataParallel) else model
    sd = {"stage": "pretrain", "step": args.steps,
          "model": raw.state_dict(), "optimizer": optimizer.state_dict()}
    if ema is not None:
        sd["ema"] = ema.state_dict()
    torch.save(sd, args.ckpt)


def _game_result_white(board):
    if board.is_checkmate():
        return -1.0 if board.turn == chess.WHITE else 1.0
    return 0.0


def _self_play_games(model, device, n_games, n_sims, c_puct, temp_plies, seed,
                     is_tpu=False, syzygy=None, book=None):
    """Batched self-play: ONE mcts_batch_deep call per ply across all games."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    active = []
    for _ in range(n_games):
        b = chess.Board()
        active.append({"board": b, "hist": (b.copy(stack=False),),
                       "positions": [], "state": SearchState(), "moves": []})
    finished = []
    while active:
        # 1) Ensure every active game has a root
        roots = []
        for g in active:
            root = g["state"].root
            if root is None or root.board.fen() != g["board"].fen():
                root = MCTSNode(None, None, P=1.0)
                root.board = g["board"].copy()
                root.hist = g["hist"]
                root.legal_moves = list(g["board"].legal_moves)
                root.legal_mask = legal_move_mask(g["board"], mirror_lr=False)
                if g["board"].is_game_over(claim_draw=True) or not root.legal_moves:
                    root.terminal = True
                    root.terminal_value = -1.0 if g["board"].is_checkmate() else 0.0
                    root.expanded = True
                g["state"].root = root
            roots.append(root)

        # 2) ONE batched MCTS call across all active games (NN eval batch = len(roots))
        mcts_batch_deep(model, device, roots, n_sims, c_puct,
                        add_noise=True, np_rng=np_rng, is_tpu=is_tpu,
                        tt=None, syzygy=syzygy, book=book, contempt=0.0)

        # 3) Advance every game one ply
        nxt = []
        for g, root in zip(active, roots):
            if root.terminal or not root.children:
                finished.append(g)
                continue
            visits = np.array([c.N for c in root.children], dtype=np.float64)
            pi = visits / visits.sum() if visits.sum() > 0 else np.ones(len(visits)) / len(visits)
            g["positions"].append({
                "hist_fens": tuple(b.fen() for b in g["hist"]),
                "pi": pi.astype(np.float32),
                "legal_ucis": [c.move.uci() for c in root.children],
                "is_black": g["board"].turn == chess.BLACK,
            })
            ply = g["board"].ply()
            idx = int(np_rng.choice(len(pi), p=pi)) if ply < temp_plies else int(np.argmax(visits))
            mv = root.children[idx].move
            g["board"].push(mv)
            g["state"].advance(mv)
            g["hist"] = (g["board"].copy(stack=False),) + g["hist"][:7]
            g["moves"].append(mv.uci())
            if g["board"].is_game_over(claim_draw=True):
                finished.append(g)
            else:
                nxt.append(g)
        active = nxt
    return finished


def _save_games_pgn(games, path, iteration):
    try:
        with open(path, "a") as f:
            for g in games:
                game = chess.pgn.Game()
                node = game
                try:
                    for uci in g.get("moves", []):
                        node = node.add_variation(chess.Move.from_uci(uci))
                except Exception:
                    continue
                game.headers["Result"] = g["board"].result()
                game.headers["Event"] = f"ChessMoE RL iter {iteration}"
                game.headers["Date"] = time.strftime("%Y.%m.%d")
                print(game, file=f, end="\n\n")
    except Exception as e:
        print(f"[RL] PGN save failed: {e}")


def _collate_rl(batch):
    pl, po, wd, ms, ml = [], [], [], [], []
    for item in batch:
        hist = [chess.Board(f) for f in item["hist_fens"]]
        planes = boards_to_lc0_planes(hist, mirror_lr=False)
        target = np.zeros(1858, dtype=np.float32)
        mask = np.zeros(1858, dtype=np.float32)
        is_b = item["is_black"]
        for uci, p in zip(item["legal_ucis"], item["pi"]):
            u = mirror_uci_for_black(uci) if is_b else uci
            idx = _lookup_uci(u)
            if idx is not None and idx < 1858:
                target[idx] += p
                mask[idx] = 1.0
        s = target.sum()
        if s > 1e-8:
            target /= s
        rw = item["result_white"]
        if rw > 0:
            wdl = np.array([0, 0, 1], dtype=np.float32) if is_b else np.array([1, 0, 0], dtype=np.float32)
        elif rw < 0:
            wdl = np.array([1, 0, 0], dtype=np.float32) if is_b else np.array([0, 0, 1], dtype=np.float32)
        else:
            wdl = np.array([0, 1, 0], dtype=np.float32)
        pl.append(planes)
        po.append(target)
        wd.append(wdl)
        ms.append(mask)
        ml.append(80.0)
    return (torch.from_numpy(np.stack(pl)), torch.from_numpy(np.stack(po)),
            torch.from_numpy(np.stack(wd)), torch.tensor(ml, dtype=torch.float32),
            torch.from_numpy(np.stack(ms)))


def rl_train(model, args, device, is_tpu, amp_dtype, scaler, ema=None, start_iter=0):
    model.train()
    buffer = deque(maxlen=args.rl_buffer_games * 100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rl_lr,
                                  betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(args.seed + 999)
    syzygy = None
    book = None
    if args.syzygy_path:
        try:
            import chess.syzygy
            syzygy = chess.syzygy.open_tablebase(args.syzygy_path)
        except Exception as e:
            print(f"[RL] syzygy failed: {e}")
    if args.book_path:
        try:
            import chess.polyglot
            book = chess.polyglot.open_reader(args.book_path)
        except Exception as e:
            print(f"[RL] book failed: {e}")
    if start_iter > 0 and os.path.exists(args.ckpt):
        try:
            ck = torch.load(args.ckpt, map_location="cpu")
            if "rl_optimizer" in ck:
                optimizer.load_state_dict(ck["rl_optimizer"])
        except Exception:
            pass
    for it in range(start_iter, args.rl_iters):
        t0 = time.time()
        raw = model.module if isinstance(model, nn.DataParallel) else model
        raw.eval()
        games = _self_play_games(raw, device, args.rl_games, args.rl_sims,
                                 args.rl_c_puct, args.rl_temp_plies,
                                 args.seed + it, is_tpu=is_tpu,
                                 syzygy=syzygy, book=book)
        raw.train()
        n_pos = 0
        n_draw = 0
        for g in games:
            rw = _game_result_white(g["board"])
            if rw == 0.0:
                n_draw += 1
            for pos in g["positions"]:
                pos["result_white"] = rw
                buffer.append(pos)
                n_pos += 1
        print(f"[RL] iter {it:03d}/{args.rl_iters} | games={len(games)} "
              f"(draws={n_draw}) | pos={n_pos} | buf={len(buffer)} | "
              f"sp={time.time() - t0:.1f}s")
        if args.rl_save_pgn and games:
            _save_games_pgn(games, args.rl_pgn_output, it)
            print(f"[RL] saved {len(games)} games -> {args.rl_pgn_output}")
        if len(buffer) < args.rl_batch:
            continue
        progress = it / max(1, args.rl_iters - 1)
        lr_now = args.rl_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        for _ in range(args.rl_updates_per_iter):
            batch = rng.sample(buffer, args.rl_batch)
            planes, pol_tgt, wdl_tgt, mlh_tgt, legal_mask = _collate_rl(batch)
            planes = planes.to(device, non_blocking=True)
            pol_tgt = pol_tgt.to(device, non_blocking=True)
            wdl_tgt = wdl_tgt.to(device, non_blocking=True)
            mlh_tgt = mlh_tgt.to(device, non_blocking=True)
            legal_mask = legal_mask.to(device, non_blocking=True)
            T = policy_temperature(it, args.rl_iters)
            pol_tgt = sharpen_policy(pol_tgt, T)
            wdl_tgt = clamp_wdl(wdl_tgt)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(device, is_tpu, amp_dtype):
                pl, wl, ml, aux = model(planes)
                masked = pl.masked_fill(legal_mask < 0.5, -1e4)
                pol_tgt = pol_tgt * legal_mask
                pol_tgt = pol_tgt / (pol_tgt.sum(-1, keepdim=True) + 1e-6)
                loss_pol = F.kl_div(F.log_softmax(masked, -1), pol_tgt,
                                    reduction="batchmean")
                loss_wdl = -(wdl_tgt * F.log_softmax(wl, -1)).sum(-1).mean()
                loss_mlh = F.huber_loss(ml, mlh_tgt, delta=20.0)
                loss = loss_pol + loss_wdl + 0.15 * loss_mlh + aux.mean()
            if is_tpu:
                loss.backward()
                xm.optimizer_step(optimizer)
                xm.mark_step()
            elif scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            if ema is not None:
                ema.update(raw)
        print(f"[RL] iter {it:03d} | lr={lr_now:.2e} | loss={loss.item():.4f}")
        raw = model.module if isinstance(model, nn.DataParallel) else model
        sd = {"stage": "rl", "rl_iter": it + 1,
              "model": raw.state_dict(), "rl_optimizer": optimizer.state_dict()}
        if ema is not None:
            sd["ema"] = ema.state_dict()
        torch.save(sd, args.ckpt)
        if hasattr(raw, "log_expert_stats"):
            raw.log_expert_stats()


# ============================================================
# 7. PLAY MODES
# ============================================================

def cmd_play_uci(args, model, device, is_tpu):
    state = SearchState()
    syzygy = None
    book = None
    if args.syzygy_path:
        try:
            import chess.syzygy
            syzygy = chess.syzygy.open_tablebase(args.syzygy_path)
        except Exception as e:
            print(f"info string syzygy failed: {e}", file=sys.stderr)
    if args.book_path:
        try:
            import chess.polyglot
            book = chess.polyglot.open_reader(args.book_path)
        except Exception as e:
            print(f"info string book failed: {e}", file=sys.stderr)
    board = chess.Board()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "uci":
            print("id name ChessMoE-30M-sub1b")
            print("id author ChessMoE")
            print("uciok")
            sys.stdout.flush()
        elif line == "isready":
            print("readyok")
            sys.stdout.flush()
        elif line == "ucinewgame":
            state = SearchState()
            board = chess.Board()
        elif line.startswith("position"):
            tokens = line.split()
            i = 1
            if tokens[i] == "startpos":
                board = chess.Board()
                i += 1
                if i < len(tokens) and tokens[i] == "moves":
                    i += 1
                    for m in tokens[i:]:
                        try:
                            board.push_uci(m)
                        except Exception:
                            break
            elif tokens[i] == "fen":
                fen = " ".join(tokens[i + 1:i + 7])
                board = chess.Board(fen)
                i += 7
                if i < len(tokens) and tokens[i] == "moves":
                    i += 1
                    for m in tokens[i:]:
                        try:
                            board.push_uci(m)
                        except Exception:
                            break
        elif line.startswith("go"):
            mv = infer_best_move(model, board, n_sims=args.uci_sims,
                                 c_puct=args.uci_cpuct, temperature=0.0,
                                 state=state, syzygy=syzygy, book=book,
                                 contempt=args.contempt, device=device,
                                 is_tpu=is_tpu)
            state.advance(mv)
            print(f"bestmove {mv.uci()}")
            sys.stdout.flush()
        elif line == "quit":
            break


def cmd_play_selfplay(args, model, device, is_tpu):
    syzygy = None
    book = None
    if args.syzygy_path:
        try:
            import chess.syzygy
            syzygy = chess.syzygy.open_tablebase(args.syzygy_path)
        except Exception:
            pass
    if args.book_path:
        try:
            import chess.polyglot
            book = chess.polyglot.open_reader(args.book_path)
        except Exception:
            pass
    pgn_file = open(args.pgn_output, "a")
    for gi in range(args.play_games):
        board = chess.Board()
        game = chess.pgn.Game()
        node = game
        state = SearchState()
        while not board.is_game_over(claim_draw=True) and board.ply() < 300:
            mv = infer_best_move(model, board, n_sims=args.play_sims,
                                 c_puct=args.uci_cpuct, temperature=args.play_temp,
                                 state=state, syzygy=syzygy, book=book,
                                 contempt=args.contempt, device=device,
                                 is_tpu=is_tpu)
            board.push(mv)
            state.advance(mv)
            node = node.add_variation(mv)
        game.headers["Result"] = board.result()
        game.headers["Event"] = "ChessMoE self-play"
        print(game, file=pgn_file, end="\n\n")
        pgn_file.flush()
        print(f"[Play] game {gi + 1}/{args.play_games} | {board.result()} | {board.ply()} plies")
    pgn_file.close()


# ============================================================
# 8. ONNX EXPORT
# ============================================================

class Lc0OnnxWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, planes):
        p, w, m, _ = self.model(planes)
        return p, w, m


def export_and_quantize_onnx(model, fp_path, int8_path):
    wrapper = Lc0OnnxWrapper(model).cpu().eval()
    dummy = torch.randn(1, 112, 8, 8)
    torch.onnx.export(wrapper, dummy, fp_path,
                      input_names=["/input/planes"],
                      output_names=["/output/policy", "/output/wdl", "/output/mlh"],
                      dynamic_axes={"/input/planes": {0: "batch"},
                                    "/output/policy": {0: "batch"},
                                    "/output/wdl": {0: "batch"},
                                    "/output/mlh": {0: "batch"}},
                      opset_version=17)
    print(f"[ONNX] FP -> {fp_path}")
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(fp_path, int8_path, weight_type=QuantType.QInt8)
        print(f"[ONNX INT8] -> {int8_path}")
    except ImportError:
        print("[ONNX INT8] pip install onnxruntime to quantize")


# ============================================================
# 9. TRAIN LOOP
# ============================================================

def _train_loop(model, args, device, is_tpu, resume_step=0, resume_iter=0):
    amp_dtype = torch.bfloat16 if is_tpu else (
        torch.float16 if device.type == "cuda" else torch.float32)
    ema = EMA(model) if args.ema else None

    if args.stage in ("pretrain", "all"):
        dataset = build_dataset(args)
        loader = DataLoader(dataset, batch_size=args.batch_size,
                            num_workers=0, pin_memory=(not is_tpu))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      betas=(0.9, 0.95), weight_decay=0.01)
        if resume_step > 0 and os.path.exists(args.ckpt):
            try:
                ck = torch.load(args.ckpt, map_location="cpu")
                if "optimizer" in ck:
                    optimizer.load_state_dict(ck["optimizer"])
                    print("[Resume] loaded pretrain optimizer")
            except Exception as e:
                print(f"[Resume] optimizer load failed: {e}")
        scaler = torch.cuda.amp.GradScaler(
            enabled=(not is_tpu and device.type == "cuda"))
        if args.qat_after_steps > 0 and resume_step < args.qat_after_steps:
            enable_qat(model, False)
        pretrain(model, optimizer, loader, args, device, is_tpu, amp_dtype,
                 scaler, ema=ema, start_step=resume_step)

    if args.stage in ("rl", "all"):
        if args.qat_after_steps > 0:
            enable_qat(model, True)
        scaler = torch.cuda.amp.GradScaler(
            enabled=(not is_tpu and device.type == "cuda"))
        rl_train(model, args, device, is_tpu, amp_dtype, scaler,
                 ema=ema, start_iter=resume_iter)

    raw = model.module if isinstance(model, nn.DataParallel) else model
    try:
        export_and_quantize_onnx(raw, "/kaggle/working/chess_moe_fp.onnx",
                                 args.onnx_out)
    except Exception as e:
        print(f"[ONNX] export skipped (non-fatal): {e}")


def _xla_spawn_main(index, args):
    device = xm.xla_device()
    torch.manual_seed(args.seed)
    cfg = ChessMoEConfig.from_preset(args.preset)
    model = Lc0ChessMoE(cfg).to(device)
    resume_step, resume_iter = 0, 0
    if os.path.exists(args.ckpt):
        try:
            ck = torch.load(args.ckpt, map_location="cpu")
            model.load_state_dict(ck["model"])
            saved_stage = ck.get("stage", "")
            if saved_stage == "pretrain":
                resume_step = ck.get("step", 0)
            elif saved_stage == "rl":
                resume_step = args.steps
                resume_iter = ck.get("rl_iter", 0)
            print(f"[XLA:{index}] resumed from {args.ckpt} "
                  f"stage={saved_stage} step={resume_step} rl_iter={resume_iter}")
        except Exception as e:
            print(f"[XLA:{index}] resume failed: {e}")
    _train_loop(model, args, device, is_tpu=True,
                resume_step=resume_step, resume_iter=resume_iter)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="moe1000_30a_sub1b",
                   choices=["debug", "dense30m", "moe256",
                            "moe1000_30a_2b", "moe1000_30a_sub1b"])
    p.add_argument("--num-experts", type=int, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--moe-impl", default=None, choices=["sparse", "naive"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt", default="/kaggle/working/chess_moe_rl.pt")
    p.add_argument("--onnx-out", default="/kaggle/working/chess_moe_lc0_int8.onnx")
    p.add_argument("--data", default="mix",
                   choices=["mix", "sf", "lc0", "pgn", "sf19deep"])
    p.add_argument("--mix-sf", type=float, default=0.25)
    p.add_argument("--mix-lc0", type=float, default=0.30)
    p.add_argument("--mix-pgn", type=float, default=0.15)
    p.add_argument("--mix-sf19", type=float, default=0.30)
    p.add_argument("--pgn-dataset", default="Lichess/lichess_games")
    p.add_argument("--pgn-column", default="pgn")
    p.add_argument("--qat-after-steps", type=int, default=0)
    p.add_argument("--stage", default="all",
                   choices=["pretrain", "rl", "play", "all"])
    p.add_argument("--rl-iters", type=int, default=10)
    p.add_argument("--rl-games", type=int, default=16)
    p.add_argument("--rl-sims", type=int, default=32)
    p.add_argument("--rl-c-puct", type=float, default=1.5)
    p.add_argument("--rl-temp-plies", type=int, default=12)
    p.add_argument("--rl-batch", type=int, default=256)
    p.add_argument("--rl-updates-per-iter", type=int, default=4)
    p.add_argument("--rl-lr", type=float, default=1e-4)
    p.add_argument("--rl-buffer-games", type=int, default=200)
    p.add_argument("--rl-save-pgn", action="store_true")
    p.add_argument("--rl-pgn-output", default="/kaggle/working/rl_selfplay.pgn")
    p.add_argument("--play-mode", default="uci", choices=["uci", "selfplay"])
    p.add_argument("--uci-sims", type=int, default=1024)
    p.add_argument("--uci-cpuct", type=float, default=1.5)
    p.add_argument("--contempt", type=float, default=0.05)
    p.add_argument("--syzygy-path", default=None)
    p.add_argument("--book-path", default=None)
    p.add_argument("--play-games", type=int, default=100)
    p.add_argument("--play-sims", type=int, default=200)
    p.add_argument("--play-temp", type=float, default=0.1)
    p.add_argument("--pgn-output", default="/kaggle/working/selfplay.pgn")
    p.add_argument("--ema", action="store_true")
    p.add_argument("--xla-spawn", action="store_true")
    args = p.parse_args()

    # ---- Auto-resume: copy checkpoint from /kaggle/input if working copy missing ----
    if not os.path.exists(args.ckpt):
        candidates = sorted(glob.glob("/kaggle/input/*/" + os.path.basename(args.ckpt)))
        if candidates:
            d = os.path.dirname(args.ckpt)
            if d:
                os.makedirs(d, exist_ok=True)
            shutil.copy(candidates[-1], args.ckpt)
            print(f"[Resume] auto-copied checkpoint from {candidates[-1]}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.xla_spawn and HAS_XLA:
        import torch_xla.distributed.xla_multiprocessing as xmp
        xmp.spawn(_xla_spawn_main, args=(args,), nprocs=8)
        return

    if HAS_XLA:
        device = xm.xla_device()
        is_tpu = True
    else:
        is_tpu = False
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    overrides = {}
    if args.num_experts is not None:
        overrides["num_experts"] = args.num_experts
    if args.top_k is not None:
        overrides["top_k"] = args.top_k
    if args.moe_impl is not None:
        overrides["moe_impl"] = args.moe_impl
    cfg = ChessMoEConfig.from_preset(args.preset, **overrides)
    model = Lc0ChessMoE(cfg).to(device)

    resume_step, resume_iter = 0, 0
    if os.path.exists(args.ckpt):
        try:
            ck = torch.load(args.ckpt, map_location="cpu")
            if args.stage == "play" and "ema" in ck and args.ema:
                model.load_state_dict({k: v.to(next(model.parameters()).dtype)
                                       for k, v in ck["ema"].items()})
                print("[Resume] loaded EMA weights")
            else:
                model.load_state_dict(ck["model"])
            saved_stage = ck.get("stage", "")
            if saved_stage == "pretrain":
                resume_step = ck.get("step", 0)
                resume_iter = 0
            elif saved_stage == "rl":
                resume_step = args.steps
                resume_iter = ck.get("rl_iter", 0)
            print(f"[Resume] stage={saved_stage} "
                  f"step={resume_step} rl_iter={resume_iter}")
        except Exception as e:
            print(f"[Resume] failed: {e}")

    active_p, total_p = model.count_parameters()
    print(f"[Model] {device} | preset={args.preset} | E={cfg.num_experts} K={cfg.top_k} "
          f"| active={active_p/1e6:.2f}M | total={total_p/1e6:.2f}M "
          f"| sparsity={total_p/max(1, active_p):.1f}x")

    if args.stage == "play":
        model.eval()
        if args.play_mode == "uci":
            cmd_play_uci(args, model, device, is_tpu)
        else:
            cmd_play_selfplay(args, model, device, is_tpu)
        return

    _train_loop(model, args, device, is_tpu,
                resume_step=resume_step, resume_iter=resume_iter)


if __name__ == "__main__":
    main()
