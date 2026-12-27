# -*- coding: utf-8 -*-
"""
predict_climax_branchsplit_fusion_decoder_5class.py  (STANDALONE)
===================================================================
Predict cho model HybridClimaXBranchSplitFusionDecoder ban 5-LOP
(train boi train_climax_branchsplit_fusion_decoder.py, version moi nhat -
GP dung region_info=None, KHONG con build_region_info).

- Kien truc duoc chep nguyen van tu file train MOI NHAT (khong phai ban
  predict_climax_branchsplit_fusion_decoder.py cu - ban do dung sai luoi GP
  (35x74 kieu cu) va sai cach xu ly GP (con goi build_region_info(), trong
  khi ban train hien tai dung region_info=None cho ca Tx lan GP)).
- KHONG can file 1.40625deg.ckpt: patch_size duoc suy ra tu chinh file .pt
  da train, trong so pretrained se bi ghi de hoan toan boi load_state_dict.
- VAN CAN package `climax` (RegionalClimaX) nam canh script hoac da cai dat.
- KHONG bat CUDA_LAUNCH_BLOCKING/TORCH_USE_CUDA_DSA (chi phuc vu debug luc
  train, lam cham inference ro ret vi ep GPU chay dong bo tung lenh).

SO VOI predict_climax_branchsplit_fusion_decoder.py (BAN CU, LOI THOI):
- GRID_LAT_GP/GRID_LON_GP: doi thanh np.arange(40,5,-1.0)/np.arange(74,148,1.0)
  (35 x 74) - KHOP DUNG luoi GP dang dung trong train_climax_branchsplit_
  fusion_decoder.py hien tai. Ban cu dung np.arange(35.0,19.9,-1.0)/
  np.arange(100.0,147.1,1.0) (luoi GP kieu CU, da doi tu lau).
- _encode_gp(): BO HAN build_region_info()/region_info - dung region_info=None
  giong het Tx, dung dung fix da ghi trong file train (patch da khop san so
  luong token GP thuc te, region_info kieu cu gay index vuot bien tren CUDA).
- Khong con phu thuoc CLIMAX_CKPT_PATH: build_climax_skeleton() dung
  RegionalClimaX rong (khong nap pretrained), patch_size suy tu chinh
  MODEL_PATH; tat ca trong so (ke ca cac phan pretrained-like) deu duoc nap
  lai day du tu state_dict da train.
"""

import os
import sys
import copy

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)   # de import duoc package `climax` canh script

import numpy as np
import pandas as pd

# Tuong thich: package climax cu co the dung np.float, np.int...
for _alias, _native in [("float", float), ("int", int), ("bool", bool),
                        ("object", object), ("complex", complex)]:
    if not hasattr(np, _alias):
        setattr(np, _alias, _native)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

from climax.regional_forecast.arch import RegionalClimaX

# ============================================================
# 1. CONFIGURATION
# ============================================================
CACHE_FILE_UNIFIED = '../heatwave_dataset_cache.npz'
LONLAT_FILE = '../Lon-Lat.xlsx'
MODEL_PATH = './Model_E2E_ClimaX_BranchSplit_FusionDecoder.pt'

OUTPUT_ROOT = './'
OUTPUT_DIR_Y = os.path.join(OUTPUT_ROOT, 'Model_E2E_ClimaX_Original_Y')

N_CLASSES = 5
IGNORE_LABEL = -1

PREDICT_BATCH_SIZE = 16

# 'all' | 'test_split' (2023-2024) | 'custom_dates'
PREDICT_MODE = 'all'
CUSTOM_BASE_DATES = [
    # '2024-07-25',
]

USE_AMP = True  # co the bat fp16 luc predict (khong anh huong train)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# 2. HANG SO KIEN TRUC (khop DUNG file train hien tai)
# ============================================================
N_SHARED_ENCODER_BLOCKS = 4
LEAD_TIME_HOURS = 0.0

GRID_LAT = np.arange(23.5, 19.25, -0.25)
GRID_LON = np.arange(102.0, 108.75, 0.25)
H_TX = len(GRID_LAT)
W_TX = len(GRID_LON)

# KHOP DUNG train_climax_branchsplit_fusion_decoder.py hien tai (35 x 74),
# KHONG dung luoi GP kieu cu 15x47 trong ban predict truoc day.
GRID_LAT_GP = np.arange(40, 5, -1.0)
GRID_LON_GP = np.arange(74, 148, 1.0)
H_GP = len(GRID_LAT_GP)
W_GP = len(GRID_LON_GP)

GP_VARIABLES = ["geopotential_850", "geopotential_500"]
TX_VARIABLES = ["2m_temperature"]

PRETRAIN_DEFAULT_VARS = [
    "land_sea_mask", "orography", "lattitude",
    "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind",
    "geopotential_50", "geopotential_250", "geopotential_500", "geopotential_600",
    "geopotential_700", "geopotential_850", "geopotential_925",
    "u_component_of_wind_50", "u_component_of_wind_250", "u_component_of_wind_500",
    "u_component_of_wind_600", "u_component_of_wind_700", "u_component_of_wind_850",
    "u_component_of_wind_925",
    "v_component_of_wind_50", "v_component_of_wind_250", "v_component_of_wind_500",
    "v_component_of_wind_600", "v_component_of_wind_700", "v_component_of_wind_850",
    "v_component_of_wind_925",
    "temperature_50", "temperature_250", "temperature_500", "temperature_600",
    "temperature_700", "temperature_850", "temperature_925",
    "relative_humidity_50", "relative_humidity_250", "relative_humidity_500",
    "relative_humidity_600", "relative_humidity_700", "relative_humidity_850",
    "relative_humidity_925",
    "specific_humidity_50", "specific_humidity_250", "specific_humidity_500",
    "specific_humidity_600", "specific_humidity_700", "specific_humidity_850",
    "specific_humidity_925",
]


# ============================================================
# 3. KIEN TRUC (chep tu file train, cap nhat theo fix GP region_info=None)
# ============================================================
def detect_patch_size_from_state_dict(state_dict):
    for k, v in state_dict.items():
        if "token_embeds" in k and torch.is_tensor(v) and v.dim() == 4:
            return int(v.shape[-1])
    raise RuntimeError("Khong tim thay token_embeds Conv2d trong state_dict de suy ra patch_size.")


def build_climax_skeleton(patch_size):
    """Dung khung RegionalClimaX giong luc train, KHONG nap pretrained
    (trong so se do load_state_dict(MODEL_PATH) ghi de toan bo)."""
    net = RegionalClimaX(
        default_vars=PRETRAIN_DEFAULT_VARS,
        img_size=[H_GP, W_GP],
        patch_size=patch_size,
        embed_dim=1024,
        depth=8,
        decoder_depth=2,
        num_heads=16,
        mlp_ratio=4.0,
        drop_path=0.1,
        drop_rate=0.1,
    )
    for m in net.modules():
        if hasattr(m, "strict_img_size"):
            m.strict_img_size = False
    return net


def resize_pos_embed_tensor(pos_embed, src_hw, dst_hw):
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    d = pos_embed.shape[-1]
    if (src_h, src_w) == (dst_h, dst_w):
        return pos_embed.detach().clone()
    grid = pos_embed.reshape(1, src_h, src_w, d).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(dst_h, dst_w), mode="bicubic", align_corners=False)
    return grid.permute(0, 2, 3, 1).reshape(1, dst_h * dst_w, d).contiguous()


def make_branch_patch_embed(pretrained_patch_embed, target_hw_pixels):
    patch_embed = copy.deepcopy(pretrained_patch_embed)
    target_h, target_w = map(int, target_hw_pixels)
    patch_embed.img_size = (target_h, target_w)

    patch_size = getattr(patch_embed, "patch_size", None)
    if patch_size is None:
        raise RuntimeError("PatchEmbed khong co thuoc tinh patch_size.")
    if isinstance(patch_size, int):
        ph = pw = patch_size
    else:
        ph, pw = int(patch_size[0]), int(patch_size[1])

    grid_h = target_h // ph
    grid_w = target_w // pw
    if hasattr(patch_embed, "grid_size"):
        patch_embed.grid_size = (grid_h, grid_w)
    if hasattr(patch_embed, "num_patches"):
        patch_embed.num_patches = grid_h * grid_w
    if hasattr(patch_embed, "strict_img_size"):
        patch_embed.strict_img_size = True
    return patch_embed


def build_branch_inputs(base_net, variable_names, target_hw_pixels):
    var_ids = base_net.get_var_ids(tuple(variable_names), "cpu")
    if torch.is_tensor(var_ids):
        var_ids = var_ids.detach().cpu().tolist()
    else:
        var_ids = list(var_ids)

    token_embeds = nn.ModuleList([
        make_branch_patch_embed(base_net.token_embeds[vid], target_hw_pixels)
        for vid in var_ids
    ])

    var_embed = nn.Parameter(
        base_net.get_var_emb(base_net.var_embed, tuple(variable_names)).detach().clone()
    )

    patch_size = base_net.patch_size
    if isinstance(patch_size, int):
        ph = pw = patch_size
    else:
        ph, pw = int(patch_size[0]), int(patch_size[1])

    src_h = base_net.img_size[0] // ph
    src_w = base_net.img_size[1] // pw
    dst_h = int(target_hw_pixels[0]) // ph
    dst_w = int(target_hw_pixels[1]) // pw
    pos_embed = nn.Parameter(
        resize_pos_embed_tensor(base_net.pos_embed.detach(), (src_h, src_w), (dst_h, dst_w))
    )
    return token_embeds, var_embed, pos_embed


def apply_input_embeddings(
    x, lead_times, token_embeds, var_embed, var_query, var_agg,
    lead_time_embed, pos_drop, pos_embed, region_info=None
):
    embeds = []
    for i, patch_embed in enumerate(token_embeds):
        embeds.append(patch_embed(x[:, i:i + 1]))
    x = torch.stack(embeds, dim=1)  # [B,V,N,D]
    x = x + var_embed.unsqueeze(2)

    b, _, n, d = x.shape
    x = torch.einsum("bvnd->bnvd", x).flatten(0, 1)  # [B*N,V,D]
    q = var_query.repeat_interleave(x.shape[0], dim=0)
    x, _ = var_agg(q, x, x)
    x = x.squeeze(1).unflatten(0, (b, n))  # [B,N,D]

    if region_info is not None:
        patch_ids = region_info["patch_ids"]
        x = x[:, patch_ids, :]
        pos_embed = pos_embed[:, patch_ids, :]

    x = x + pos_embed
    x = x + lead_time_embed(lead_times.unsqueeze(-1)).unsqueeze(1)
    x = pos_drop(x)
    return x


def run_blocks(blocks, x):
    for blk in blocks:
        x = blk(x)
    return x


def pad_to_patch_multiple(x, patch_size):
    h, w = x.shape[-2:]
    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x, (pad_h, pad_w)


def crop_field(x, orig_h, orig_w):
    return x[..., :orig_h, :orig_w]


class ResidualLatentFusion(nn.Module):
    def __init__(self, embed_dim, t_out, dropout_rate=0.3):
        super().__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        init_vals = torch.linspace(0.05, 0.3, t_out).view(1, t_out, 1, 1)
        self.gp_scale = nn.Parameter(init_vals)

    def forward(self, tx_tokens, gp_tokens, t_out):
        tx = tx_tokens[:, -t_out:]
        gp = gp_tokens[:, -t_out:]
        return self.norm(tx + self.gp_scale * self.dropout(gp))


class HybridClimaXBranchSplitFusionDecoder(nn.Module):
    def __init__(self, climax_net, patch_size, n_station, lag_days,
                 n_classes=N_CLASSES, n_shared_blocks=N_SHARED_ENCODER_BLOCKS,
                 t_out=30):
        super().__init__()
        self.climax_net = climax_net
        self.patch_size = patch_size
        self.n_station = n_station
        self.lag_days = lag_days
        self.n_shared_blocks = n_shared_blocks
        self.t_out = t_out
        self.embed_dim = int(climax_net.pos_embed.shape[-1])
        self.decoder_target_var = "2m_temperature"

        if not (0 < n_shared_blocks < len(climax_net.blocks)):
            raise ValueError(
                f"n_shared_blocks={n_shared_blocks}, depth={len(climax_net.blocks)} khong hop le."
            )

        self.tx_pad_h = (patch_size - H_TX % patch_size) % patch_size
        self.tx_pad_w = (patch_size - W_TX % patch_size) % patch_size
        self.H_TX_PAD = H_TX + self.tx_pad_h
        self.W_TX_PAD = W_TX + self.tx_pad_w
        self.n_ph_tx = self.H_TX_PAD // patch_size
        self.n_pw_tx = self.W_TX_PAD // patch_size
        self.n_tx_tokens = self.n_ph_tx * self.n_pw_tx

        self.n_ph_gp = H_GP // patch_size
        self.n_pw_gp = W_GP // patch_size
        self.n_gp_tokens = self.n_ph_gp * self.n_pw_gp

        self.tx_token_embeds, self.tx_var_embed, self.tx_pos_embed = build_branch_inputs(
            climax_net, TX_VARIABLES, [self.H_TX_PAD, self.W_TX_PAD]
        )
        self.gp_token_embeds, self.gp_var_embed, self.gp_pos_embed = build_branch_inputs(
            climax_net, GP_VARIABLES, [H_GP, W_GP]
        )

        self.tx_specific_blocks = nn.ModuleList([
            copy.deepcopy(b) for b in climax_net.blocks[n_shared_blocks:]
        ])

        self.fusion = ResidualLatentFusion(self.embed_dim, t_out, dropout_rate=0.3)

        self.station_idx = None
        self.station_dense = nn.Linear(1, 32)

        u1 = 32
        self.u1 = u1
        self.lag_conv1 = nn.Conv1d(1, u1, kernel_size=3, padding=1)
        self.lag_conv2 = nn.Conv1d(u1, u1, kernel_size=3, padding=1)
        self.lag_proj = nn.Linear(u1 * lag_days, t_out * u1)

        self.station_fused_dense = nn.Linear(u1 * 2, u1)
        self.out_dense = nn.Linear(u1, u1)
        self.out_dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(u1, n_classes)

        self.decoder_var_id = int(
            climax_net.get_var_ids((self.decoder_target_var,), "cpu")[0]
        )

    def set_station_indices(self, station_flat_idx):
        self.station_idx = torch.tensor(station_flat_idx, dtype=torch.long)

    def _encode_tx(self, x_tx, B, T, device):
        x = x_tx.reshape(B * T, H_TX, W_TX, 1).permute(0, 3, 1, 2).contiguous()
        x, _ = pad_to_patch_multiple(x, self.patch_size)
        lead_times = torch.full((B * T,), LEAD_TIME_HOURS, device=device, dtype=torch.float32)
        x = apply_input_embeddings(
            x, lead_times, self.tx_token_embeds, self.tx_var_embed,
            self.climax_net.var_query, self.climax_net.var_agg,
            self.climax_net.lead_time_embed, self.climax_net.pos_drop,
            self.tx_pos_embed, region_info=None
        )
        x = run_blocks(self.climax_net.blocks[:self.n_shared_blocks], x)
        x = run_blocks(self.tx_specific_blocks, x)
        return x

    def _encode_gp(self, x_gp, B, T, device):
        _, _, H_gp, W_gp, C_gp = x_gp.shape
        if (H_gp, W_gp) != (H_GP, W_GP):
            raise RuntimeError(f"GP grid runtime={(H_gp, W_gp)} khong khop config={(H_GP, W_GP)}.")
        if C_gp != len(GP_VARIABLES):
            raise RuntimeError(f"GP channels={C_gp} khong khop GP_VARIABLES={len(GP_VARIABLES)}.")
        x = x_gp.reshape(B * T, H_gp, W_gp, C_gp).permute(0, 3, 1, 2).contiguous()
        lead_times = torch.full((B * T,), LEAD_TIME_HOURS, device=device, dtype=torch.float32)
        # KHOP file train hien tai: region_info=None (KHONG goi build_region_info()
        # nua - ban predict cu con dung, gay lech so token/index vuot bien).
        x = apply_input_embeddings(
            x, lead_times, self.gp_token_embeds, self.gp_var_embed,
            self.climax_net.var_query, self.climax_net.var_agg,
            self.climax_net.lead_time_embed, self.climax_net.pos_drop,
            self.gp_pos_embed, region_info=None
        )
        x = run_blocks(self.climax_net.blocks[:self.n_shared_blocks], x)
        x = run_blocks(self.climax_net.blocks[self.n_shared_blocks:], x)
        return x

    def _gp_tokens_to_tx_grid(self, gp_tokens, B, T):
        d = gp_tokens.shape[-1]
        x = gp_tokens.reshape(B * T, self.n_ph_gp, self.n_pw_gp, d).permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(self.n_ph_tx, self.n_pw_tx),
                          mode="bicubic", align_corners=False)
        x = x.permute(0, 2, 3, 1).reshape(B * T, self.n_tx_tokens, d)
        return x.reshape(B, T, self.n_tx_tokens, d)

    def _decode_true_climax(self, fused_tokens, B, T):
        tokens = fused_tokens.reshape(B * T, self.n_tx_tokens, self.embed_dim)
        tokens = self.climax_net.norm(tokens)
        patch_values = self.climax_net.head(tokens)
        decoded_all = self.climax_net.unpatchify(
            patch_values, h=self.H_TX_PAD, w=self.W_TX_PAD
        )
        tx_field = decoded_all[:, self.decoder_var_id:self.decoder_var_id + 1]
        tx_field = crop_field(tx_field, H_TX, W_TX)
        return tx_field.reshape(B, T, 1, H_TX, W_TX)

    def _station_from_decoded_tx(self, tx_field, B, T, device):
        if self.station_idx is None:
            raise RuntimeError("Chua set_station_indices().")
        flat = tx_field.reshape(B, T, H_TX * W_TX)
        station = flat[:, :, self.station_idx.to(device)]
        return station.unsqueeze(-1)

    def forward(self, x_tx, x_gp, x_lag):
        B, T = x_tx.shape[:2]
        device = x_tx.device

        tx_tokens = self._encode_tx(x_tx, B, T, device).reshape(
            B, T, self.n_tx_tokens, self.embed_dim
        )
        gp_tokens = self._encode_gp(x_gp, B, T, device).reshape(
            B, T, self.n_gp_tokens, self.embed_dim
        )

        gp_tx_tokens = self._gp_tokens_to_tx_grid(gp_tokens, B, T)
        fused = self.fusion(tx_tokens, gp_tx_tokens, self.t_out)

        decoded_tx = self._decode_true_climax(fused, B, self.t_out)
        x_station = self._station_from_decoded_tx(decoded_tx, B, self.t_out, device)
        x_station = F.gelu(self.station_dense(x_station))

        lag_days, n_station = x_lag.shape[1], x_lag.shape[2]
        if n_station != self.n_station:
            raise RuntimeError(f"X_lag n_station={n_station} != model n_station={self.n_station}.")
        x_lag_c = x_lag.permute(0, 2, 1).reshape(B * n_station, 1, lag_days)
        x_lag_c = F.gelu(self.lag_conv1(x_lag_c))
        x_lag_c = F.gelu(self.lag_conv2(x_lag_c))
        x_lag_flat = x_lag_c.reshape(B, n_station, self.u1 * lag_days)
        lag_temporal = F.gelu(self.lag_proj(x_lag_flat))
        lag_attended = lag_temporal.reshape(
            B, n_station, self.t_out, self.u1
        ).permute(0, 2, 1, 3)

        x_station_fused = F.gelu(
            self.station_fused_dense(torch.cat([x_station, lag_attended], dim=-1))
        )
        x_out = F.gelu(self.out_dense(x_station_fused))
        x_out = self.out_dropout(x_out)
        return self.classifier(x_out)  # (B, t_out, n_station, N_CLASSES) - logits


def compute_station_flat_indices(station_lat, station_lon, grid_lat, grid_lon):
    row_idx = np.array([np.argmin(np.abs(grid_lat - la)) for la in station_lat])
    col_idx = np.array([np.argmin(np.abs(grid_lon - lo)) for lo in station_lon])
    return (row_idx * len(grid_lon) + col_idx).tolist()


# ============================================================
# 4. DATASET CHO PREDICT (khong can y)
# ============================================================
class PredictDataset(Dataset):
    def __init__(self, x_tx, x_gp, x_lag):
        self.x_tx = x_tx
        self.x_gp = x_gp
        self.x_lag = x_lag

    def __len__(self):
        return len(self.x_tx)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.x_tx[idx]).float(),
            torch.from_numpy(self.x_gp[idx]).float(),
            torch.from_numpy(self.x_lag[idx]).float(),
        )


def export_to_excel(values_2d, names, forecast_dates, out_path):
    date_cols = [d.strftime('%Y-%m-%d') for d in forecast_dates]
    df_out = pd.DataFrame(values_2d.T, columns=date_cols)
    df_out.insert(0, 'Tram', names)
    df_out.to_excel(out_path, index=False, sheet_name='Sheet1')


# ============================================================
# 5. LOAD DATA
# ============================================================
print("\n" + "=" * 70)
print("NAP DU LIEU")
print("=" * 70, flush=True)

data = np.load(CACHE_FILE_UNIFIED, allow_pickle=True)
X_tx_all = data['X_tx']
X_gp_all = data['X_gp']
X_lag_all = data['X_lag']
Y_raw_all = data['Y']
dates_arr = pd.to_datetime(np.array(data['dates']).astype(str))
years = dates_arr.year

if X_tx_all.shape[2:] != (H_TX, W_TX, len(TX_VARIABLES)):
    raise RuntimeError(
        f"X_tx shape={X_tx_all.shape} khong khop expected (*,*,{H_TX},{W_TX},{len(TX_VARIABLES)})."
    )
if X_gp_all.shape[2:] != (H_GP, W_GP, len(GP_VARIABLES)):
    raise RuntimeError(
        f"X_gp shape={X_gp_all.shape} khong khop expected (*,*,{H_GP},{W_GP},{len(GP_VARIABLES)}). "
        f"Kiem tra cache co dung la ban da doi sang luoi GP 40-6N,74-147E,1do hay khong."
    )

T_OUT = int(Y_raw_all.shape[1])
LAG_SHAPE = X_lag_all.shape[1:]

print(f"X_tx  : {X_tx_all.shape}")
print(f"X_gp  : {X_gp_all.shape}")
print(f"X_lag : {X_lag_all.shape}")
print(f"T_OUT : {T_OUT}")
print(f"So mau: {len(dates_arr)}", flush=True)

# ============================================================
# 6. LOAD STATIONS
# ============================================================
df_lonlat = pd.read_excel(LONLAT_FILE)
if 'station_names' in data:
    station_names = list(data['station_names'])
else:
    station_names = df_lonlat['Stations'].tolist()

station_lat = df_lonlat['Lat'].values.astype('float64')
station_lon = df_lonlat['Lon'].values.astype('float64')
STATION_FLAT_IDX = compute_station_flat_indices(station_lat, station_lon, GRID_LAT, GRID_LON)
N_STATION = len(STATION_FLAT_IDX)

if X_lag_all.shape[2] != N_STATION:
    raise ValueError(f"X_lag co {X_lag_all.shape[2]} tram, Lon-Lat.xlsx co {N_STATION} tram.")
print(f"So tram: {N_STATION}", flush=True)

# ============================================================
# 7. SELECT SAMPLES
# ============================================================
if PREDICT_MODE == 'all':
    sel_idx = np.arange(len(dates_arr))
elif PREDICT_MODE == 'test_split':
    sel_idx = np.where((years >= 2023) & (years <= 2024))[0]
elif PREDICT_MODE == 'custom_dates':
    if len(CUSTOM_BASE_DATES) == 0:
        raise ValueError("CUSTOM_BASE_DATES dang trong.")
    sel_idx = []
    for date in pd.to_datetime(CUSTOM_BASE_DATES):
        matches = np.where(dates_arr == date)[0]
        if len(matches) > 0:
            sel_idx.append(matches[0])
        else:
            print(f"[WARNING] Khong tim thay {date.date()} trong cache.")
    sel_idx = np.array(sel_idx, dtype=int)
else:
    raise ValueError("PREDICT_MODE khong hop le.")

if len(sel_idx) == 0:
    raise ValueError("Khong co mau nao duoc chon de predict.")

X_tx_pred = X_tx_all[sel_idx]
X_gp_pred = X_gp_all[sel_idx]
X_lag_pred = X_lag_all[sel_idx]
base_dates_pred = dates_arr[sel_idx]

print(f"\n-> PREDICT_MODE = {PREDICT_MODE}")
print(f"-> So mau se predict = {len(sel_idx)}")
print(f"-> Tu {base_dates_pred.min().date()} den {base_dates_pred.max().date()}", flush=True)

# ============================================================
# 8. BUILD MODEL + LOAD WEIGHTS
# ============================================================
print("\n" + "=" * 70)
print("BUILD MODEL")
print("=" * 70, flush=True)

print(f"-> Load weights: {MODEL_PATH}", flush=True)
state_dict = torch.load(MODEL_PATH, map_location="cpu")
if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
    # phong truong hop tro nham file checkpoint day du (..._ckpt_last.pt)
    state_dict = state_dict["model_state_dict"]

patch_size = detect_patch_size_from_state_dict(state_dict)
print(f"-> patch_size suy ra tu .pt = {patch_size}", flush=True)

climax_net = build_climax_skeleton(patch_size)
model = HybridClimaXBranchSplitFusionDecoder(
    climax_net,
    patch_size,
    n_station=N_STATION,
    lag_days=LAG_SHAPE[0],
    t_out=T_OUT,
).to(DEVICE)
model.set_station_indices(STATION_FLAT_IDX)

missing, unexpected = model.load_state_dict(state_dict, strict=True)
model.eval()
del state_dict
print("-> Load weights THANH CONG (strict=True, khop 100%).", flush=True)

gp_scale_vals = model.fusion.gp_scale.detach().cpu().numpy().reshape(-1)
print(f"-> gp_scale_factor da nap: {gp_scale_vals}", flush=True)

# ============================================================
# 9. PREDICT (5-lop, softmax -> proba)
# ============================================================
print("\n" + "=" * 70)
print("PREDICT 5-CLASS PROBABILITY")
print("=" * 70, flush=True)

loader = DataLoader(
    PredictDataset(X_tx_pred, X_gp_pred, X_lag_pred),
    batch_size=PREDICT_BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True
)

all_proba = []
with torch.no_grad():
    for x_tx, x_gp, x_lag in tqdm(loader, desc="Predicting"):
        x_tx = x_tx.to(DEVICE, non_blocking=True)
        x_gp = x_gp.to(DEVICE, non_blocking=True)
        x_lag = x_lag.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(USE_AMP and DEVICE == "cuda")):
            logits = model(x_tx, x_gp, x_lag)
            proba = F.softmax(logits.float(), dim=-1)
        all_proba.append(proba.cpu().numpy())

pred_c_proba = np.concatenate(all_proba, axis=0)  # (N_sel, T_OUT, N_STATION, N_CLASSES)
print(f"Prediction shape: {pred_c_proba.shape}", flush=True)

expected_shape = (len(sel_idx), T_OUT, N_STATION, N_CLASSES)
if pred_c_proba.shape != expected_shape:
    raise RuntimeError(
        f"Shape prediction khong dung.\nExpected: {expected_shape}\nGot     : {pred_c_proba.shape}"
    )

# ============================================================
# 10. PROBABILITY -> EXPECTED VALUE + HARD CLASS
# ============================================================
weights = np.arange(1, N_CLASSES + 1, dtype='float32')
pred_expected_value = np.sum(pred_c_proba * weights, axis=-1)
print("-> Da tinh Expected Value.", flush=True)

# ============================================================
# 11. EXPORT
# ============================================================
os.makedirs(OUTPUT_DIR_Y, exist_ok=True)

print("\n" + "=" * 70)
print("XUAT EXCEL")
print("=" * 70, flush=True)

n_ok = 0
n_err = 0

for i, base_date in enumerate(base_dates_pred):
    try:
        forecast_dates = pd.date_range(start=base_date + pd.Timedelta(days=1), periods=T_OUT, freq='D')
        base_date_str = base_date.strftime('%Y-%m-%d')

        y_orig = pred_expected_value[i]
        export_to_excel(
            y_orig, station_names, forecast_dates,
            os.path.join(OUTPUT_DIR_Y, f'Pred_Station_{base_date_str}.xlsx')
        )
        n_ok += 1
    except Exception as e:
        n_err += 1
        print(f"[LOI] Mau {i} (base_date={base_date.date()}): {e}", flush=True)

    if (i + 1) % 20 == 0 or i == len(base_dates_pred) - 1:
        print(f"-> Da xuat {i + 1}/{len(base_dates_pred)} (OK={n_ok}, Loi={n_err})", flush=True)

print("\n" + "=" * 70)
print("HOAN TAT")
print("=" * 70)
print(f"OK   : {n_ok}")
print(f"LOI  : {n_err}")
print(f"\nY Expected Value : {OUTPUT_DIR_Y}/")
print("\nModel prediction da hoan tat.")
