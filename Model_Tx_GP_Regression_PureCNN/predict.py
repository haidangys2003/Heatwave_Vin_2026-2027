# -*- coding: utf-8 -*-
"""
predict_Tx_GP_TrueSpectral_AFNO_Regression.py
==============================================

Load Model C - "Hybrid 100% Pure" True Spectral AFNO ban REGRESSION
(train boi train_C_AFNO_HparamSearch_Regression.py) va:
1. Du bao gia tri hoi quy lien tuc (station_reg_out, 1 kenh).
2. Tinh dao ham bac 1 theo lead-time (dY/dt).
3. Xuat 2 nhom Excel: Predicted Value / Derivative dY/dt.

SO VOI BAN CLASSIFICATION (predict_Tx_GP_TrueSpectral_AFNO_v3.py):
- Output head cua model doi tu Dense(N_CLASSES, softmax) -> Dense(1, linear).
  => KHONG con xac suat 5 lop, KHONG con buoc "proba -> Expected Value".
  Gia tri model tra ve DA CHINH LA gia tri du bao (Expected Value tuong duong).
- BO HOAN TOAN nhom "Hard Class" (truoc day lay tu argmax(proba)+1). Voi
  regression thi khong co phan phoi xac suat de argmax nua. Neu can quy doi
  nguoc ve lop 1-5 (vi du theo nguong nhiet do), hay tu bo sung ham
  `regression_value_to_class()` o duoi voi nguong phu hop voi cach scale
  Y luc train (xem CACHE_FILE_REG / Y da scale nhu the nao).
- MODEL_C_PATH, BEST_CONFIG_PATH doi sang file cua ban Regression.
- build_model(): output layer va compute_output_shape phai khop dung ban
  train regression (Dense(1), khong Dropout them o output ngoai Dropout(0.3)
  truoc do - giu nguyen kien truc than model, chi doi head cuoi).
- Kiem tra shape prediction: (N, T_OUT, N_STATION, 1) thay vi (N, T_OUT, N_STATION, 5).
- Them buoc INVERSE ROBUST SCALER ngay sau khi squeeze prediction:
  Y_goc = Y_reg * IQR + MEDIAN, voi MEDIAN=30.4, IQR=7.2 (dung dung cong
  thuc RobustScaler luc chuan hoa Y truoc khi train). Tat ca cac output
  xuat ra (Predicted Value va dY/dt) deu o don vi thuc te (da inverse-scale),
  KHONG con o thang do da chuan hoa.
"""

import os
import json
import inspect
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
import keras


# ============================================================
# 0. KERAS COMPATIBILITY
# ============================================================

def _make_initializer_tolerant(cls):
    orig_init = cls.__init__
    allowed = set(inspect.signature(orig_init).parameters.keys())

    def _tolerant_init(self, *args, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if k in allowed}
        orig_init(self, *args, **kwargs)

    cls.__init__ = _tolerant_init


for _name in [
    'VarianceScaling', 'GlorotUniform', 'GlorotNormal',
    'HeUniform', 'HeNormal', 'LecunUniform', 'LecunNormal',
    'RandomNormal', 'RandomUniform', 'TruncatedNormal',
    'Orthogonal'
]:
    _cls = getattr(keras.initializers, _name, None)
    if _cls is not None:
        _make_initializer_tolerant(_cls)


# ============================================================
# 1. CONFIGURATION
# ============================================================

CACHE_FILE_REG = '../heatwave_dataset_cache_regression.npz'
LONLAT_FILE = '../Lon-Lat.xlsx'

# File trong so cua model REGRESSION (Giai doan 2 - Final Train)
MODEL_C_PATH = './Model_Tx_GP_CNN_AFNO_Regression.keras'
BEST_CONFIG_PATH = './afno_best_config_regression.json'

OUTPUT_ROOT = './'
OUTPUT_DIR_Y = os.path.join(OUTPUT_ROOT, 'Model_Tx_GP_AFNO_Regression_Y')

# N_CLASSES chi con dung de tham chieu (vd. neu ban tu quy doi nguoc ve lop),
# KHONG con anh huong toi shape output cua model (gio la 1 kenh).
N_CLASSES = 5
IGNORE_LABEL = -1

# GRID TX: 23.5-19.5N, 102-108.5E, 0.25deg -> 17 x 27 (giong het script train)
GRID_LAT = np.arange(23.5, 19.5 - 1e-9, -0.25)
GRID_LON = np.arange(102.0, 108.5 + 1e-9, 0.25)

H_TX = len(GRID_LAT)
W_TX = len(GRID_LON)

EXPECTED_TX_SPATIAL = (H_TX, W_TX)
EXPECTED_GP_SPATIAL = (35, 74)

U1 = 32
TOKEN_SIZE = 4
AFNO_NUM_BLOCKS = 16

# Khop voi GIANT_DENSE_DROPOUT luc train (chi la tham so cua layer, khong
# anh huong ket qua inference)
GIANT_DENSE_DROPOUT = 0.3

PREDICT_BATCH_SIZE = 2

# ------------------------------------------------------------
# Inverse RobustScaler: luc train, Y_reg = (Y_goc - MEDIAN) / IQR
# => Y_goc = Y_reg * IQR + MEDIAN
# ------------------------------------------------------------
Y_SCALER_MEDIAN = 30.4
Y_SCALER_IQR = 7.2

# ------------------------------------------------------------
# Che do du bao (Prediction mode):
#   'all'          : du bao toan bo cache
#   'test_split'   : du bao nam 2023-2024
#   'custom_dates' : chi du bao cac ngay chi dinh
# ------------------------------------------------------------

PREDICT_MODE = 'all'

CUSTOM_BASE_DATES = [
    # '2024-07-25',
    # '2024-08-01',
]


# ============================================================
# 2. CUSTOM LAYER: DropPath
# ============================================================

@keras.saving.register_keras_serializable(package="Custom", name="DropPath")
class DropPath(tf.keras.layers.Layer):

    def __init__(self, drop_prob=0.1, **kwargs):
        super().__init__(**kwargs)
        self.drop_prob = drop_prob

    def call(self, inputs, training=None):
        if not training or self.drop_prob == 0.0:
            return inputs

        keep_prob = 1.0 - self.drop_prob
        shape = (tf.shape(inputs)[0],) + (1,) * (len(inputs.shape) - 1)
        random_tensor = keep_prob + tf.random.uniform(shape, dtype=inputs.dtype)
        binary_tensor = tf.floor(random_tensor)

        return tf.math.divide(inputs, keep_prob) * binary_tensor

    def get_config(self):
        config = super().get_config()
        config.update({"drop_prob": self.drop_prob})
        return config


# ============================================================
# 3. CUSTOM LAYER: ConvNeXtBlock2D
# ============================================================

@keras.saving.register_keras_serializable(package="Custom", name="ConvNeXtBlock2D")
class ConvNeXtBlock2D(tf.keras.layers.Layer):

    def __init__(self, dim, kernel_size=3, drop_path_prob=0.2, **kwargs):
        super().__init__(**kwargs)

        self.dim = dim
        self.kernel_size = kernel_size
        self.drop_path_prob = drop_path_prob

        self.dwconv = layers.Conv2D(
            dim,
            kernel_size=kernel_size,
            padding='same',
            groups=dim
        )
        self.norm = layers.LayerNormalization(epsilon=1e-6)
        self.pwconv1 = layers.Dense(4 * dim)
        self.act = layers.Activation('gelu')
        self.pwconv2 = layers.Dense(dim)
        self.drop_path = DropPath(drop_path_prob)

    def call(self, inputs, training=None):

        is_5d = len(inputs.shape) == 5

        if is_5d:
            shape = tf.shape(inputs)
            B, T, H, W, C = shape[0], shape[1], shape[2], shape[3], shape[4]
            x = tf.reshape(inputs, (-1, H, W, C))
        else:
            x = inputs

        residual = x

        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = residual + self.drop_path(x, training=training)

        if is_5d:
            x = tf.reshape(x, (B, T, H, W, self.dim))

        return x

    def compute_output_shape(self, input_shape):
        return input_shape[:-1] + (self.dim,)

    def get_config(self):
        config = super().get_config()
        config.update({
            "dim": self.dim,
            "kernel_size": self.kernel_size,
            "drop_path_prob": self.drop_path_prob
        })
        return config


# ============================================================
# 4. CUSTOM LAYER: TRUE SPECTRAL AFNO
# ============================================================

@keras.saving.register_keras_serializable(package="Custom", name="AFNOBlock2D")
class AFNOBlock2D(tf.keras.layers.Layer):

    def __init__(
        self,
        dim,
        num_blocks=16,
        modes_h=None,
        modes_w=None,
        sparsity_threshold=0.01,
        **kwargs
    ):
        super().__init__(**kwargs)

        assert dim % num_blocks == 0, \
            "dim phai chia het cho num_blocks"

        self.dim = dim
        self.num_blocks = num_blocks
        self.block_c = dim // num_blocks

        self._modes_h_arg = modes_h
        self._modes_w_arg = modes_w
        self.sparsity_threshold = sparsity_threshold

        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)

        self.mlp = models.Sequential([
            layers.Dense(4 * dim, activation='gelu'),
            layers.Dropout(0.2),
            layers.Dense(dim)
        ])

        self.height = None
        self.width = None
        self.w_freq = None
        self.modes_h = None
        self.modes_w = None

        self.w1_real = None
        self.w1_imag = None
        self.w2_real = None
        self.w2_imag = None
        self.b1_real = None
        self.b1_imag = None
        self.b2_real = None
        self.b2_imag = None

    def build(self, input_shape):

        if len(input_shape) == 5:
            H, W, C = input_shape[2], input_shape[3], input_shape[4]
        else:
            H, W, C = input_shape[1], input_shape[2], input_shape[3]

        assert C == self.dim, (
            f"AFNOBlock2D: input channels ({C}) "
            f"!= dim ({self.dim})"
        )

        self.height = int(H)
        self.width = int(W)
        self.w_freq = self.width // 2 + 1

        max_modes_h = max(1, self.height // 2)

        # Giong het script train: dung truthiness (None hoac 0 -> mac dinh)
        self.modes_h = (
            min(self._modes_h_arg, max_modes_h)
            if self._modes_h_arg else max_modes_h
        )

        self.modes_w = (
            min(self._modes_w_arg, self.w_freq)
            if self._modes_w_arg else self.w_freq
        )

        w_init = tf.keras.initializers.GlorotUniform()
        z_init = tf.keras.initializers.Zeros()

        shape_w = (
            self.modes_h,
            self.modes_w,
            self.num_blocks,
            self.block_c,
            self.block_c
        )

        shape_b = (
            self.modes_h,
            self.modes_w,
            self.num_blocks,
            self.block_c
        )

        self.w1_real = self.add_weight(
            name="w1_real", shape=shape_w, initializer=w_init, trainable=True
        )
        self.w1_imag = self.add_weight(
            name="w1_imag", shape=shape_w, initializer=z_init, trainable=True
        )
        self.w2_real = self.add_weight(
            name="w2_real", shape=shape_w, initializer=w_init, trainable=True
        )
        self.w2_imag = self.add_weight(
            name="w2_imag", shape=shape_w, initializer=z_init, trainable=True
        )
        self.b1_real = self.add_weight(
            name="b1_real", shape=shape_b, initializer=z_init, trainable=True
        )
        self.b1_imag = self.add_weight(
            name="b1_imag", shape=shape_b, initializer=z_init, trainable=True
        )
        # KHOP script train: b2_real dung w_init (GlorotUniform)
        self.b2_real = self.add_weight(
            name="b2_real", shape=shape_b, initializer=w_init, trainable=True
        )
        self.b2_imag = self.add_weight(
            name="b2_imag", shape=shape_b, initializer=z_init, trainable=True
        )

        super().build(input_shape)

    def _soft_shrink(self, x_complex):

        if self.sparsity_threshold <= 0.0:
            return x_complex

        magnitude = tf.abs(x_complex)
        magnitude_shrunk = tf.nn.relu(magnitude - self.sparsity_threshold)
        scale = tf.math.divide_no_nan(magnitude_shrunk, magnitude)

        return x_complex * tf.cast(scale, x_complex.dtype)

    def call(self, inputs, training=None):

        is_5d = len(inputs.shape) == 5

        if is_5d:
            shape = tf.shape(inputs)
            Bt, T, H, W, C = shape[0], shape[1], shape[2], shape[3], shape[4]
            x_in = tf.reshape(inputs, (-1, H, W, C))
        else:
            x_in = inputs

        residual = x_in

        x = self.norm1(x_in)
        x = tf.cast(x, tf.float32)

        x_t = tf.transpose(x, perm=[0, 3, 1, 2])
        x_ft = tf.signal.rfft2d(x_t, fft_length=[self.height, self.width])
        x_ft = tf.transpose(x_ft, perm=[0, 2, 3, 1])

        Bsz = tf.shape(x_ft)[0]

        x_blocks = tf.reshape(
            x_ft, (Bsz, self.height, self.w_freq, self.num_blocks, self.block_c)
        )

        w1c = tf.complex(self.w1_real, self.w1_imag)
        w2c = tf.complex(self.w2_real, self.w2_imag)
        b1c = tf.complex(self.b1_real, self.b1_imag)
        b2c = tf.complex(self.b2_real, self.b2_imag)

        def _mix(chunk):
            h1 = tf.einsum('bhwnc,hwncd->bhwnd', chunk, w1c) + b1c
            h1 = tf.complex(tf.nn.relu(tf.math.real(h1)), tf.nn.relu(tf.math.imag(h1)))
            h2 = tf.einsum('bhwnc,hwncd->bhwnd', h1, w2c) + b2c
            return self._soft_shrink(h2)

        top_in = x_blocks[:, :self.modes_h, :self.modes_w]
        bot_in = x_blocks[:, self.height - self.modes_h:, :self.modes_w]

        top_out = _mix(top_in)
        bot_out = _mix(bot_in)

        pad_h = self.height - self.modes_h
        pad_w = self.w_freq - self.modes_w

        top_padded = tf.pad(top_out, [[0, 0], [0, pad_h], [0, pad_w], [0, 0], [0, 0]])
        bot_padded = tf.pad(bot_out, [[0, 0], [pad_h, 0], [0, pad_w], [0, 0], [0, 0]])

        out_blocks = top_padded + bot_padded

        out_ft = tf.reshape(out_blocks, (Bsz, self.height, self.w_freq, self.dim))
        out_ft = tf.transpose(out_ft, perm=[0, 3, 1, 2])

        x_spatial = tf.signal.irfft2d(out_ft, fft_length=[self.height, self.width])
        x_spatial = tf.transpose(x_spatial, perm=[0, 2, 3, 1])

        x = residual + x_spatial
        x = x + self.mlp(self.norm2(x), training=training)

        if is_5d:
            x = tf.reshape(x, (Bt, T, H, W, self.dim))

        return x

    def compute_output_shape(self, input_shape):
        return input_shape[:-1] + (self.dim,)

    def get_config(self):
        config = super().get_config()
        config.update({
            "dim": self.dim,
            "num_blocks": self.num_blocks,
            "modes_h": self._modes_h_arg,
            "modes_w": self._modes_w_arg,
            "sparsity_threshold": self.sparsity_threshold
        })
        return config


# ============================================================
# 5. CUSTOM LAYER: RESIDUAL INJECTION (gate theo tung ngay)
# ============================================================

@keras.saving.register_keras_serializable(
    package="Custom",
    name="ResidualInjectionWithLearnableScale"
)
class ResidualInjectionWithLearnableScale(tf.keras.layers.Layer):
    """gp_scale shape (t_out, 1), khoi tao linspace(0.05, 0.3), trainable."""

    def __init__(self, vector_dim, t_out=30, dropout_rate=0.4, **kwargs):
        super().__init__(**kwargs)
        self.vector_dim = vector_dim
        self.t_out = t_out
        self.dropout_rate = dropout_rate
        self.proj_gp = layers.Dense(vector_dim)
        self.dropout = layers.Dropout(dropout_rate)
        self.norm = layers.LayerNormalization(epsilon=1e-6)

        init_vals = np.linspace(0.05, 0.3, t_out).astype('float32')
        self.gp_scale = self.add_weight(
            name="gp_scale_factor", shape=(t_out, 1),
            initializer=tf.keras.initializers.Constant(init_vals.reshape(-1, 1)),
            trainable=True
        )

    def call(self, tx_dec_init, gp_vector, training=None):
        gp_p = self.dropout(self.proj_gp(gp_vector), training=training)
        fused = self.norm(tx_dec_init + self.gp_scale * gp_p)
        return fused

    def compute_output_shape(self, input_shape):
        if (
            isinstance(input_shape, (list, tuple))
            and len(input_shape) > 0
            and isinstance(input_shape[0], (list, tuple))
        ):
            return tuple(input_shape[0])
        return tuple(input_shape)

    def get_config(self):
        config = super().get_config()
        config.update({
            "vector_dim": self.vector_dim,
            "t_out": self.t_out,
            "dropout_rate": self.dropout_rate
        })
        return config


# ============================================================
# 6. CUSTOM LAYER: STATION GATHER
# ============================================================

@keras.saving.register_keras_serializable(
    package="Custom",
    name="StationGather"
)
class StationGather(tf.keras.layers.Layer):

    def __init__(self, flat_indices, **kwargs):
        super().__init__(**kwargs)

        self.flat_indices = list(flat_indices)
        self.idx = tf.constant(self.flat_indices, dtype=tf.int32)

    def call(self, inputs):
        return tf.gather(inputs, self.idx, axis=2)

    def compute_output_shape(self, input_shape):
        return (
            input_shape[:2]
            + (len(self.flat_indices),)
            + tuple(input_shape[3:])
        )

    def get_config(self):
        return {"flat_indices": self.flat_indices}


# ============================================================
# 7. STATION GRID INDEX
# ============================================================

def compute_station_flat_indices(station_lat, station_lon, grid_lat, grid_lon):
    row_idx = np.array([np.argmin(np.abs(grid_lat - la)) for la in station_lat])
    col_idx = np.array([np.argmin(np.abs(grid_lon - lo)) for lo in station_lon])
    return (row_idx * len(grid_lon) + col_idx).tolist()


# ============================================================
# 8. BUILD MODEL (KHOP build_hybrid_100_percent_pure_model - REGRESSION)
# ============================================================

def build_model(
    gp_shape,
    lag_shape,
    t_out,
    station_flat_idx,
    afno_modes_h,
    afno_modes_w,
    afno_sparsity_threshold,
    giant_dense_dropout=GIANT_DENSE_DROPOUT
):
    u1 = U1
    u2 = u1 * 2
    vector_dim = H_TX * W_TX * TOKEN_SIZE

    # 1. LOCAL TX (ConvNeXt)
    input_tx = layers.Input(shape=(31, H_TX, W_TX, 1), name='input_tx_local')
    x_tx = layers.Conv3D(u1, (3, 3, 3), padding='same', name='tx_stem_conv')(input_tx)
    x_tx = ConvNeXtBlock2D(dim=u1, drop_path_prob=0.2)(x_tx)
    x_tx = layers.Dense(u2)(x_tx)
    tx_enc_out = ConvNeXtBlock2D(dim=u2, drop_path_prob=0.3)(x_tx)
    tx_vector = layers.Reshape((31, vector_dim))(
        layers.Conv3D(TOKEN_SIZE, (1, 1, 1), activation='relu')(tx_enc_out)
    )

    # 2. GLOBAL GP + TRUE SPECTRAL AFNO
    input_gp = layers.Input(shape=gp_shape, name='input_gp_global')
    x_gp = layers.Conv3D(u1, (3, 3, 3), padding='same', activation='gelu')(input_gp)
    x_gp = AFNOBlock2D(
        dim=u1, num_blocks=AFNO_NUM_BLOCKS,
        modes_h=afno_modes_h, modes_w=afno_modes_w,
        sparsity_threshold=afno_sparsity_threshold
    )(x_gp)
    x_gp = layers.Dense(u2)(x_gp)
    gp_enc_out = AFNOBlock2D(
        dim=u2, num_blocks=AFNO_NUM_BLOCKS,
        modes_h=afno_modes_h, modes_w=afno_modes_w,
        sparsity_threshold=afno_sparsity_threshold
    )(x_gp)

    gp_resized = layers.TimeDistributed(
        layers.Resizing(H_TX, W_TX, interpolation='bilinear')
    )(gp_enc_out)
    gp_vector = layers.Reshape((31, vector_dim))(
        layers.Conv3D(TOKEN_SIZE, (1, 1, 1), activation='relu')(gp_resized)
    )

    tx_dec_init = layers.Lambda(lambda t: t[:, -t_out:, :])(tx_vector)
    gp_dec_init = layers.Lambda(lambda t: t[:, -t_out:, :])(gp_vector)

    fused_vector = ResidualInjectionWithLearnableScale(
        vector_dim=vector_dim, t_out=t_out, dropout_rate=giant_dense_dropout
    )(tx_dec_init, gp_dec_init)

    # 3. GATHER STATIONS
    x_station = layers.Reshape((t_out, H_TX * W_TX, TOKEN_SIZE))(fused_vector)
    x_station = StationGather(flat_indices=station_flat_idx)(x_station)
    x_station = layers.Dense(u1, activation='gelu')(x_station)

    # 4. LAG BRANCH
    lag_days, n_station = lag_shape
    input_lag = layers.Input(shape=lag_shape, name='input_lag_station')

    lag_input = layers.Permute((2, 1))(input_lag)
    lag_input = layers.Reshape((n_station, lag_days, 1))(lag_input)

    x_lag = layers.TimeDistributed(layers.Conv1D(u1, 3, padding='same', activation='gelu'))(
        layers.TimeDistributed(layers.Conv1D(u1, 3, padding='same', activation='gelu'))(lag_input)
    )

    x_lag_flatten = layers.Permute((1, 2, 3))(x_lag)
    x_lag_flatten = layers.Reshape((n_station, lag_days * u1))(x_lag_flatten)

    lag_temporal_proj = layers.TimeDistributed(
        layers.Dense(t_out * u1, activation='gelu')
    )(x_lag_flatten)
    # (khong Dropout o day - khop ban train)

    lag_attended_seq = layers.Reshape((n_station, t_out, u1))(lag_temporal_proj)
    lag_attended_seq_perm = layers.Permute((2, 1, 3))(lag_attended_seq)

    # 5. FUSION
    x_station_fused = layers.Concatenate(axis=-1)([x_station, lag_attended_seq_perm])
    x_station_fused = layers.Dense(u1, activation='gelu')(x_station_fused)
    # (khong Dropout 0.15 - khop ban train)

    # 6. OUTPUT HEAD -- REGRESSION: 1 kenh, khong con softmax N_CLASSES
    x_out = layers.TimeDistributed(layers.Dense(u1, activation='gelu'))(x_station_fused)
    x_out = layers.Dropout(0.3)(x_out)
    outputs = layers.Dense(1, activation=None, name='station_reg_out')(x_out)

    return models.Model(
        inputs=[input_tx, input_gp, input_lag],
        outputs=outputs,
        name='Model_C_TrueSpectral_AFNO_Regression'
    )


# ============================================================
# 9. LOAD DATA (dung cache REGRESSION)
# ============================================================

print("\n" + "=" * 70)
print("NAP DU LIEU")
print("=" * 70, flush=True)

data = np.load(CACHE_FILE_REG, allow_pickle=True)

X_tx = data['X_tx']
X_gp = data['X_gp']
X_lag = data['X_lag']

# Kiem tra shape cache khop voi model da train (Tx 17x27, GP 35x74)
if X_tx.ndim != 5 or tuple(X_tx.shape[2:4]) != EXPECTED_TX_SPATIAL:
    raise ValueError(
        f"X_tx trong cache co shape {X_tx.shape}; expected (N, 31, {H_TX}, {W_TX}, C). "
        f"Kiem tra cache Tx co dung luoi 23.5-19.5N, 102-108.5E, 0.25 do."
    )
if X_gp.ndim != 5 or tuple(X_gp.shape[2:4]) != EXPECTED_GP_SPATIAL:
    raise ValueError(
        f"X_gp trong cache co shape {X_gp.shape}; expected spatial (35, 74) "
        f"cho luoi GP 40-6N, 74-147E, 1 do."
    )

dates_arr = pd.to_datetime(data['dates'])
years = dates_arr.year

Y_shape_ref = data['Y'].shape
T_OUT = int(Y_shape_ref[1])

print(f"X_tx  : {X_tx.shape}")
print(f"X_gp  : {X_gp.shape}")
print(f"X_lag : {X_lag.shape}")
print(f"T_OUT : {T_OUT}")
print(f"So mau: {len(dates_arr)}", flush=True)


# ============================================================
# 10. LOAD STATIONS
# ============================================================

df_lonlat = pd.read_excel(LONLAT_FILE)

if 'station_names' in data:
    station_names = list(data['station_names'])
else:
    station_names = df_lonlat['Stations'].tolist()

station_lat = df_lonlat['Lat'].values.astype('float64')
station_lon = df_lonlat['Lon'].values.astype('float64')

N_STATION = len(station_names)

STATION_FLAT_IDX = compute_station_flat_indices(station_lat, station_lon, GRID_LAT, GRID_LON)

print(f"So tram: {N_STATION}", flush=True)


# ============================================================
# 11. LOAD BEST AFNO CONFIG (Giai doan 1 - Random Search, regression)
# ============================================================

if not os.path.exists(BEST_CONFIG_PATH):
    raise FileNotFoundError(f"Khong tim thay file config: {BEST_CONFIG_PATH}")

with open(BEST_CONFIG_PATH, 'r') as f:
    best_config = json.load(f)

AFNO_MODES_H = int(best_config['afno_modes_h'])
AFNO_MODES_W = int(best_config['afno_modes_w'])
AFNO_SPARSITY = float(best_config['afno_sparsity_threshold'])

print("\nAFNO configuration:")
print(f"  modes_h            = {AFNO_MODES_H}")
print(f"  modes_w            = {AFNO_MODES_W}")
print(f"  sparsity_threshold = {AFNO_SPARSITY}")
print(f"  num_blocks         = {AFNO_NUM_BLOCKS}")
print(f"  giant_dense_dropout= {GIANT_DENSE_DROPOUT}", flush=True)


# ============================================================
# 12. SELECT SAMPLES
# ============================================================

if PREDICT_MODE == 'all':
    sel_idx = np.arange(len(dates_arr))
elif PREDICT_MODE == 'test_split':
    sel_mask = (years >= 2023) & (years <= 2024)
    sel_idx = np.where(sel_mask)[0]
elif PREDICT_MODE == 'custom_dates':
    if len(CUSTOM_BASE_DATES) == 0:
        raise ValueError("CUSTOM_BASE_DATES dang trong.")
    target_dates = pd.to_datetime(CUSTOM_BASE_DATES)
    sel_idx = []
    for date in target_dates:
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

X_tx_pred = X_tx[sel_idx]
X_gp_pred = X_gp[sel_idx]
X_lag_pred = X_lag[sel_idx]

base_dates_pred = dates_arr[sel_idx]

GP_SHAPE = X_gp.shape[1:]
LAG_SHAPE = X_lag.shape[1:]

print(f"\n-> PREDICT_MODE = {PREDICT_MODE}")
print(f"-> So mau se predict = {len(sel_idx)}")
print(f"-> Tu {base_dates_pred.min().date()} den {base_dates_pred.max().date()}", flush=True)


# ============================================================
# 13. BUILD MODEL + LOAD WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("BUILD MODEL")
print("=" * 70, flush=True)

model_c = build_model(
    gp_shape=GP_SHAPE,
    lag_shape=LAG_SHAPE,
    t_out=T_OUT,
    station_flat_idx=STATION_FLAT_IDX,
    afno_modes_h=AFNO_MODES_H,
    afno_modes_w=AFNO_MODES_W,
    afno_sparsity_threshold=AFNO_SPARSITY,
    giant_dense_dropout=GIANT_DENSE_DROPOUT
)

print("-> Dang khoi tao (build) toan bo cac layer...", flush=True)
dummy_tx = tf.zeros((1, 31, H_TX, W_TX, 1), dtype=tf.float32)
dummy_gp = tf.zeros((1,) + GP_SHAPE, dtype=tf.float32)
dummy_lag = tf.zeros((1,) + LAG_SHAPE, dtype=tf.float32)
_ = model_c([dummy_tx, dummy_gp, dummy_lag], training=False)

print(f"-> Load weights: {MODEL_C_PATH}", flush=True)
model_c.load_weights(MODEL_C_PATH)
print("-> Load weights THANH CONG.", flush=True)

# In gp_scale theo tung ngay (doi chieu voi log PrintScaleCallback luc train)
for layer in model_c.layers:
    if isinstance(layer, ResidualInjectionWithLearnableScale):
        scale_vals = layer.gp_scale.numpy().flatten()
        print(f"-> gp_scale_factor da nap: {scale_vals}", flush=True)
        break


# ============================================================
# 14. PREDICT (REGRESSION - 1 kenh, khong con proba)
# ============================================================

print("\n" + "=" * 70)
print("PREDICT GIA TRI HOI QUY LIEN TUC")
print("=" * 70, flush=True)

pred_c_reg = model_c.predict(
    [X_tx_pred, X_gp_pred, X_lag_pred],
    batch_size=PREDICT_BATCH_SIZE,
    verbose=1
)

print(f"Prediction shape (truoc squeeze): {pred_c_reg.shape}")

expected_shape = (len(sel_idx), T_OUT, N_STATION, 1)

if pred_c_reg.shape != expected_shape:
    raise RuntimeError(
        f"Shape prediction khong dung.\n"
        f"Expected: {expected_shape}\n"
        f"Got     : {pred_c_reg.shape}"
    )

# Bo kenh cuoi (1) -> (N, T_OUT, N_STATION)
pred_value_scaled = pred_c_reg[..., 0]

print(f"Prediction shape (sau squeeze) : {pred_value_scaled.shape}")

# Inverse RobustScaler -> tra ve don vi thuc te (vd. do C)
# Y_goc = Y_reg * IQR + MEDIAN
pred_value = pred_value_scaled * Y_SCALER_IQR + Y_SCALER_MEDIAN

print(
    f"-> Da inverse-transform RobustScaler "
    f"(median={Y_SCALER_MEDIAN}, IQR={Y_SCALER_IQR})."
)
print(
    f"   Vi du mau dau tien - scaled: min={pred_value_scaled[0].min():.3f}, "
    f"max={pred_value_scaled[0].max():.3f} | "
    f"goc: min={pred_value[0].min():.3f}, max={pred_value[0].max():.3f}"
)


# ============================================================
# 15. (TUY CHON) QUY DOI GIA TRI HOI QUY -> LOP 1-5
# ============================================================
# Ban Regression KHONG con proba nen KHONG the argmax de ra Hard Class nhu
# ban Classification. Neu can mot ban "hard class" tuong duong (vi du de
# doi chieu nguong canh bao), hay tu dinh nghia nguong quy doi.
# LUU Y: pred_value o day DA duoc inverse-transform RobustScaler (don vi
# thuc te, vd do C) - nen thresholds truyen vao cung phai la don vi thuc te,
# KHONG phai don vi da scale.

def regression_value_to_class(y_values, thresholds=None):
    """Vi du quy doi (CAN CHINH LAI thresholds cho dung voi cach scale Y
    thuc te luc train truoc khi su dung).
    thresholds: danh sach 4 nguong tang dan chia gia tri thanh 5 lop (1..5).
    """
    if thresholds is None:
        raise ValueError(
            "Chua khai bao thresholds phu hop voi cach scale Y_reg luc train."
        )
    thresholds = np.asarray(thresholds, dtype='float32')
    return (np.searchsorted(thresholds, y_values, side='right') + 1).astype('int32')

# ============================================================
# 17. CREATE OUTPUT DIRECTORIES
# ============================================================

os.makedirs(OUTPUT_DIR_Y, exist_ok=True)

# ============================================================
# 18. EXCEL EXPORT FUNCTION
# ============================================================

def export_to_excel(values_2d, station_names, forecast_dates, out_path):
    date_cols = [d.strftime('%Y-%m-%d') for d in forecast_dates]
    df_out = pd.DataFrame(values_2d.T, columns=date_cols)
    df_out.insert(0, 'Tram', station_names)
    df_out.to_excel(out_path, index=False, sheet_name='Sheet1')


# ============================================================
# 19. EXPORT ALL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("XUAT EXCEL")
print("=" * 70, flush=True)

n_ok = 0
n_err = 0

for i, base_date in enumerate(base_dates_pred):
    try:
        forecast_dates = pd.date_range(start=base_date + pd.Timedelta(days=1), periods=T_OUT, freq='D')
        base_date_str = base_date.strftime('%Y-%m-%d')

        # Predicted Value (regression, thay the cho Expected Value cu)
        y_pred = pred_value[i]
        out_path_y = os.path.join(OUTPUT_DIR_Y, f'Pred_Station_{base_date_str}.xlsx')
        export_to_excel(y_pred, station_names, forecast_dates, out_path_y)
      
        n_ok += 1

    except Exception as e:
        n_err += 1
        print(f"[LOI] Mau {i} (base_date={base_date.date()}): {e}", flush=True)

    if (i + 1) % 20 == 0 or i == len(base_dates_pred) - 1:
        print(f"-> Da xuat {i + 1}/{len(base_dates_pred)} (OK={n_ok}, Loi={n_err})", flush=True)


# ============================================================
# 20. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("HOAN TAT")
print("=" * 70)
print(f"OK   : {n_ok}")
print(f"LOI  : {n_err}")
print(f"\nGia tri du bao (regression) : {OUTPUT_DIR_Y}/")
print("\nModel prediction da hoan tat.")
