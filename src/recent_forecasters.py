#!/usr/bin/env python3
"""
recent_forecasters.py -- PatchTST, Informer, TimesNet and a GATE-GNN-style graph ensemble
(Reviewer 3 comment 4; Reviewer 2 comment 1).

All models are trained and scored on EXACTLY the folds, windows, reporting delay, delta target, train-only scaling and
early-stopping rule of hatcn_ensemble.py, then compared with the saved HATCN-Ensemble predictions (paired block
bootstrap + Diebold-Mariano, Holm over this family).

IMPORTANT (state this in the paper): these are compact Keras re-implementations adapted to a 16-week look-back, not
the authors' reference code.
  * PatchTST  (Nie et al., ICLR 2023): univariate ILI channel, instance normalisation, patches 4 / stride 2.
              An extra long-context run (--long-context 52) is reported because the method targets long inputs.
  * Informer  (Zhou et al., AAAI 2021): ProbSparse attention, distilling encoder, generative one-shot decoder.
  * TimesNet  (Wu et al., ICLR 2023): FFT period discovery, 2-D inception blocks.
  * GATE-GNN  (Fofanah et al., ESWA 255:124602, 2024) is a NODE-CLASSIFICATION method for imbalanced graphs and has
              no forecasting formulation. "GATE-GNN (adapted)" keeps its central idea - an attention-weighted ensemble
              of GCN, GraphSAGE and GAT modules - on the region graph with a regression head. Its domain-adversarial
              transfer module is omitted (there is no source graph).

  python recent_forecasters.py --data-mode real_cdc --cache-csv cdc_snapshot.csv --drop-last-weeks 2 \
         --seeds 42,43,44 --existing-dir flu_output_full --output-dir out_recent
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hatcn_ensemble as H  # noqa: E402
import revcommon as C  # noqa: E402
from extra_analyses import build_plan, prepare_fold  # noqa: E402

tf, layers = H.tf, H.layers


# =============================================================================
# PatchTST
# =============================================================================
def encoder_layer(x, d_model, heads, d_ff, drop):
    a = layers.MultiHeadAttention(heads, d_model // heads, dropout=drop)(x, x)
    x = layers.LayerNormalization()(x + layers.Dropout(drop)(a))
    f = layers.Dense(d_ff, activation="gelu")(x)
    f = layers.Dense(d_model)(layers.Dropout(drop)(f))
    return layers.LayerNormalization()(x + layers.Dropout(drop)(f))


@tf.keras.utils.register_keras_serializable(package="rev")
class Positional(layers.Layer):
    def build(self, shape):
        self.p = self.add_weight(name="pos", shape=(1, int(shape[1]), int(shape[2])),
                                 initializer=tf.keras.initializers.RandomUniform(-.02, .02))

    def call(self, x):
        return x + self.p


@tf.keras.utils.register_keras_serializable(package="rev")
class Patching(layers.Layer):
    """[B, L] -> [B, n_patches, patch_len]; the last value is repeated `stride` times first (as in PatchTST)."""

    def __init__(self, patch_len=4, stride=2, **kw):
        super().__init__(**kw)
        self.patch_len, self.stride = patch_len, stride

    def call(self, z):
        z = tf.concat([z, tf.repeat(z[:, -1:], self.stride, axis=1)], axis=1)
        return tf.signal.frame(z, self.patch_len, self.stride, axis=1)


@tf.keras.utils.register_keras_serializable(package="rev")
class Gain(layers.Layer):
    """Per-horizon gain applied after de-normalisation (input and target use different scalers)."""

    def build(self, shape):
        self.g = self.add_weight(name="gain", shape=(int(shape[-1]),), initializer="ones")

    def call(self, x):
        return x * self.g


def build_patchtst(seq_len, n_features, horizon, target_channel, d_model=32, heads=4, n_layers=2):
    inp = layers.Input((seq_len, n_features))
    z = layers.Lambda(lambda x: x[:, :, target_channel])(inp)
    mean = layers.Lambda(lambda v: tf.reduce_mean(v, 1, keepdims=True))(z)
    std = layers.Lambda(lambda v: tf.math.reduce_std(v, 1, keepdims=True) + 1e-2)(z)
    last = layers.Lambda(lambda v: v[:, -1:])(z)
    zn = layers.Lambda(lambda t: (t[0] - t[1]) / t[2])([z, mean, std])
    x = layers.Dense(d_model)(Patching(4, 2)(zn))
    x = layers.Dropout(.2)(Positional()(x))
    for _ in range(n_layers):
        x = encoder_layer(x, d_model, heads, 2 * d_model, .2)
    y = layers.Dense(horizon)(layers.Dropout(.2)(layers.Flatten()(x)))        # forecast in normalised units
    # de-normalise and express as a change from the last observed value (the pipeline's delta target)
    y = layers.Lambda(lambda t: t[0] * t[1] + t[2] - t[3])([y, std, mean, last])
    return compile_model(tf.keras.Model(inp, Gain()(y), name="PatchTST"))


# =============================================================================
# Informer
# =============================================================================
@tf.keras.utils.register_keras_serializable(package="rev")
class ProbSparseAttention(layers.Layer):
    """Only the u = c*ln(L_Q) most 'active' queries attend; the rest receive the mean of V (encoder) or the running
    sum of V (causal decoder self-attention), exactly as in Zhou et al."""

    def __init__(self, d_model, heads, factor=3, causal=False, **kw):
        super().__init__(**kw)
        self.d_model, self.heads, self.factor, self.causal = d_model, heads, factor, causal
        dk = d_model // heads
        self.wq, self.wk, self.wv = (layers.Dense(heads * dk) for _ in range(3))
        self.wo = layers.Dense(d_model)
        self.dk = dk

    def call(self, q_in, kv_in, training=None):
        H_, dk = self.heads, self.dk

        def split(t):
            s = tf.shape(t)
            return tf.transpose(tf.reshape(t, (s[0], s[1], H_, dk)), (0, 2, 1, 3))   # [B,H,L,dk]

        q, k, v = split(self.wq(q_in)), split(self.wk(kv_in)), split(self.wv(kv_in))
        LQ, LK = int(q_in.shape[1]), int(kv_in.shape[1])
        u_k = min(LK, int(np.ceil(self.factor * np.log(max(LK, 2)))))
        u_q = min(LQ, int(np.ceil(self.factor * np.log(max(LQ, 2)))))
        keys = tf.range(LK)
        if training:
            keys = tf.random.shuffle(keys)
        sample = tf.gather(k, keys[:u_k], axis=2)
        s = tf.matmul(q, sample, transpose_b=True)                                  # [B,H,LQ,u_k]
        sparsity = tf.reduce_max(s, -1) - tf.reduce_mean(s, -1)
        top = tf.math.top_k(sparsity, k=u_q).indices                                # [B,H,u_q]
        q_top = tf.gather(q, top, batch_dims=2)
        scores = tf.matmul(q_top, k, transpose_b=True) / np.sqrt(dk)
        if self.causal:
            pos = tf.range(LK)[None, None, None, :]
            scores = tf.where(pos <= top[..., None], scores, -1e9)
            context = tf.cumsum(v, axis=2)
        else:
            context = tf.repeat(tf.reduce_mean(v, 2, keepdims=True), LQ, axis=2)
        attn = tf.matmul(tf.nn.softmax(scores, -1), v)                              # [B,H,u_q,dk]
        mask = tf.one_hot(top, LQ, dtype=v.dtype)                                   # [B,H,u_q,LQ]
        picked = tf.reduce_sum(mask, axis=2)[..., None]                             # [B,H,LQ,1]
        out = context * (1.0 - picked) + tf.einsum("bhuq,bhud->bhqd", mask, attn)
        out = tf.reshape(tf.transpose(out, (0, 2, 1, 3)), (-1, LQ, H_ * dk))
        return self.wo(out)


def ff_block(x, d_model, d_ff, drop):
    f = layers.Dense(d_ff, activation="gelu")(x)
    return layers.LayerNormalization()(x + layers.Dropout(drop)(layers.Dense(d_model)(f)))


def build_informer(seq_len, n_features, horizon, delay=1, d_model=32, heads=4, drop=.1):
    label, pred = seq_len // 2, delay + horizon
    inp = layers.Input((seq_len, n_features))

    def embed(t):
        e = layers.Conv1D(d_model, 3, padding="same", use_bias=False)(t)
        return layers.Dropout(drop)(Positional()(e))

    x = embed(inp)
    for i in range(2):
        a = ProbSparseAttention(d_model, heads)(x, x)
        x = layers.LayerNormalization()(x + layers.Dropout(drop)(a))
        x = ff_block(x, d_model, 2 * d_model, drop)
        if i == 0:                                                       # self-attention distilling
            x = layers.Conv1D(d_model, 3, padding="same", activation="elu")(x)
            x = layers.MaxPooling1D(3, strides=2, padding="same")(x)
    dec_in = layers.Lambda(lambda t: tf.concat([t[:, -label:, :], tf.zeros_like(t[:, :pred, :])], axis=1))(inp)
    y = embed(dec_in)
    a = ProbSparseAttention(d_model, heads, causal=True)(y, y)
    y = layers.LayerNormalization()(y + layers.Dropout(drop)(a))
    c = layers.MultiHeadAttention(heads, d_model // heads, dropout=drop)(y, x)
    y = layers.LayerNormalization()(y + layers.Dropout(drop)(c))
    y = ff_block(y, d_model, 2 * d_model, drop)
    y = layers.Dense(1)(y)
    y = layers.Lambda(lambda t: t[:, -horizon:, 0])(y)
    return compile_model(tf.keras.Model(inp, y, name="Informer"))


# =============================================================================
# TimesNet
# =============================================================================
@tf.keras.utils.register_keras_serializable(package="rev")
class TimesBlock(layers.Layer):
    def __init__(self, length, d_model, d_ff, top_k=3, **kw):
        super().__init__(**kw)
        self.length, self.top_k = length, top_k
        self.c1 = [layers.Conv2D(d_ff, k, padding="same") for k in (1, 3, 5)]
        self.c2 = [layers.Conv2D(d_model, k, padding="same") for k in (1, 3, 5)]
        self.periods = [length // f for f in range(1, length // 2 + 1)]       # frequency 1 .. L/2

    def call(self, x):
        L = self.length
        spec = tf.signal.rfft(tf.transpose(x, (0, 2, 1)))                      # [B, C, L//2+1]
        amp = tf.reduce_mean(tf.abs(spec), axis=1)[:, 1:len(self.periods) + 1]  # drop the DC term
        _, top = tf.math.top_k(tf.reduce_mean(amp, 0), k=self.top_k)           # periods shared by the batch
        outs = []
        for p in self.periods:                                                 # all candidates; top-k selected below
            n = int(np.ceil(L / p))
            z = tf.concat([x, tf.zeros_like(x[:, :n * p - L, :])], axis=1)
            z = tf.reshape(z, (-1, n, p, x.shape[2]))
            h = tf.nn.gelu(tf.add_n([c(z) for c in self.c1]) / 3.0)
            h = tf.add_n([c(h) for c in self.c2]) / 3.0
            outs.append(tf.reshape(h, (-1, n * p, x.shape[2]))[:, :L, :])
        stack = tf.stack(outs, axis=-1)                                        # [B, L, C, n_periods]
        sel = tf.gather(stack, top, axis=-1)
        w = tf.nn.softmax(tf.gather(amp, top, axis=1), axis=1)                 # [B, top_k]
        return tf.reduce_sum(sel * w[:, None, None, :], axis=-1)


def build_timesnet(seq_len, n_features, horizon, delay=1, d_model=24, n_blocks=2):
    total = seq_len + delay + horizon
    inp = layers.Input((seq_len, n_features))
    x = layers.Conv1D(d_model, 3, padding="same", use_bias=False)(inp)
    x = layers.Permute((2, 1))(layers.Dense(total)(layers.Permute((2, 1))(x)))  # extend the time axis
    for _ in range(n_blocks):
        x = layers.LayerNormalization()(x + layers.Dropout(.1)(TimesBlock(total, d_model, d_model)(x)))
    y = layers.Dense(1)(x)
    y = layers.Lambda(lambda t: t[:, -horizon:, 0])(y)
    return compile_model(tf.keras.Model(inp, y, name="TimesNet"))


def compile_model(m, lr=1e-3):
    m.compile(tf.keras.optimizers.Adam(lr, clipnorm=1.0), loss=tf.keras.losses.Huber())
    return m


# =============================================================================
# GATE-GNN (adapted): attention-weighted ensemble of GCN / GraphSAGE / GAT on the region graph
# =============================================================================
@tf.keras.utils.register_keras_serializable(package="rev")
class GraphEnsembleAttention(layers.Layer):
    def __init__(self, A, units, heads=4, **kw):
        super().__init__(**kw)
        self.A = np.asarray(A, np.float32)
        self.units, self.heads = units, heads
        self.gcn, self.sage_self, self.sage_nb = (layers.Dense(units) for _ in range(3))
        self.gat_w = layers.Dense(units * heads, use_bias=False)
        self.att_src, self.att_dst = layers.Dense(heads, use_bias=False), layers.Dense(heads, use_bias=False)
        self.gat_out = layers.Dense(units)
        self.score = layers.Dense(1)

    def call(self, h):                                    # h: [B, R, F]
        A = tf.constant(self.A)
        adj = tf.cast(A > 0, tf.float32)
        gcn = self.gcn(tf.einsum("ij,bjf->bif", A, h))
        nb = adj / tf.maximum(tf.reduce_sum(adj, 1, keepdims=True), 1.0)
        sage = self.sage_self(h) + self.sage_nb(tf.einsum("ij,bjf->bif", nb, h))
        R = int(h.shape[1])
        z = tf.reshape(self.gat_w(h), (-1, R, self.heads, self.units))
        e = tf.nn.leaky_relu(self.att_src(h)[:, :, None, :] + self.att_dst(h)[:, None, :, :], 0.2)  # [B,R,R,K]
        e = tf.where(adj[None, :, :, None] > 0, e, -1e9)
        alpha = tf.nn.softmax(e, axis=2)
        gat = self.gat_out(tf.reshape(tf.einsum("bijk,bjkf->bikf", alpha, z), (-1, R, self.heads * self.units)))
        stack = tf.stack([tf.nn.gelu(gcn), tf.nn.gelu(sage), tf.nn.gelu(gat)], axis=2)       # [B,R,3,U]
        w = tf.nn.softmax(self.score(tf.tanh(stack)), axis=2)                                # ensemble weights
        return tf.reduce_sum(w * stack, axis=2)


def build_gate_gnn(seq_len, n_regions, n_features, horizon, A, units=32):
    inp = layers.Input((seq_len, n_regions, n_features))
    x = layers.Permute((2, 1, 3))(inp)                                             # [B,R,T,F]
    x = layers.TimeDistributed(layers.Conv1D(units, 3, padding="causal", activation="gelu"))(x)
    x = layers.TimeDistributed(layers.Conv1D(units, 3, padding="causal", dilation_rate=2, activation="gelu"))(x)
    x = layers.TimeDistributed(layers.Flatten())(x)
    h = layers.Dense(units, activation="gelu")(x)
    for _ in range(2):
        h = layers.LayerNormalization()(h + layers.Dropout(.1)(GraphEnsembleAttention(A, units)(h)))
    y = layers.Dense(horizon)(layers.Dense(64, activation="gelu")(h))
    return compile_model(tf.keras.Model(inp, layers.Permute((2, 1))(y), name="GATE_GNN_adapted"), 7e-4)


def panel_with_gaps(sample, region_order):
    """Origin dates x regions panel. Dates lacking any region are dropped (needed for graph models)."""
    return H.panelise_sample_set(sample, region_order)


def run_gate(D, args, seed):
    tr, va, te, anchor = D["tr"], D["va"], D["te"], D["anchor"]
    order = sorted(pd.unique(tr.regions).astype(str))
    Xtr, ytr, _ = panel_with_gaps(tr, order)
    Xv, yv, dv = panel_with_gaps(va, order)
    Xte, _, dte = panel_with_gaps(te, order)
    A = H.build_functional_adjacency(Xtr, D["keep_f"], top_k=3)           # training-only correlations
    if set(order) <= set(H.HHS_OFFICE_COORDS):
        A_geo, _ = H.build_hhs_geographic_adjacency(order)
        A = H._normalise_adjacency(((A > 0) | (A_geo > 0)).astype(np.float32) - np.eye(len(order)))
    atr, av, ate = (anchor.panel(x)[:, None, :] for x in (Xtr, Xv, Xte))
    dtr = ytr - atr
    scale = max(float(np.subtract(*np.percentile(dtr, [75, 25]))), 1e-6)
    H.set_seed(seed)
    m = build_gate_gnn(Xtr.shape[1], len(order), Xtr.shape[3], ytr.shape[1], A)
    cb = [H.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)]
    m.fit(Xtr, dtr / scale, validation_data=(Xv, (yv - av) / scale), epochs=args.epochs,
          batch_size=max(8, args.batch_size // 2), verbose=0, callbacks=cb)
    rows_dates = {pd.Timestamp(d) for d in dte}
    p = np.full(te.y.shape, np.nan, np.float32)
    pred = m.predict(Xte, verbose=0) * scale + ate
    di = {pd.Timestamp(d): i for i, d in enumerate(dte)}
    for i, (d, r) in enumerate(zip(te.origin_dates, te.regions)):
        if pd.Timestamp(d) in rows_dates:
            p[i] = np.clip(pred[di[pd.Timestamp(d)], :, order.index(str(r))], 0, None)
    return p, m.count_params()


# =============================================================================
def fit_wrapped(name, builder, D, args, seed):
    """Same training protocol as NeuralForecastModel (date-grouped early stopping, delta target, RobustScaler)."""
    original = H.build_hybrid_model
    H.build_hybrid_model = lambda L, F, h, variant: builder(L, F, h)
    try:
        nf = H.NeuralForecastModel(name, D["anchor"], args.nn_restarts).fit(
            D["tr"].X, D["train"].y, args.epochs, args.batch_size, seed, D["train"].origin_dates)
    finally:
        H.build_hybrid_model = original
    return nf.predict(D["te"].X), nf.model.count_params()


def long_context_fold(args, features, item, D, length):
    """Univariate windows of `length` weeks, same cuts; test rows aligned to the reference fold."""
    sp, _, _ = H.make_temporal_samples(features, ["ili_current"], length, args.horizon, item["cuts"],
                                       args.reporting_delay_weeks, verbose=False,
                                       boundary_embargo=args.boundary_embargo)
    prep = H.InputPreprocessor()
    prep.fit(sp["train"].X)
    anchor = H.make_anchor(args.target_mode, prep, ["ili_current"])
    ri, ni = H.align_to_reference(D["test"], sp["test"])
    if len(ri) != len(D["test"].y):
        raise ValueError("long-context windows do not cover every reference test row")
    te = sp["test"].with_X(prep.transform(sp["test"].X[ni]))
    return dict(tr=sp["train"].with_X(prep.transform(sp["train"].X)), train=sp["train"], te=te, anchor=anchor)


def main():
    p = H.build_parser()
    p.set_defaults(output_dir="out_recent", seeds="42,43,44")
    p.add_argument("--existing-dir", required=True, help="output directory of hatcn_ensemble.py (v14)")
    p.add_argument("--models", default="patchtst,patchtst_long,informer,timesnet,gate")
    p.add_argument("--long-context", type=int, default=52)
    p.add_argument("--report-only", action="store_true", help="rebuild the tables from saved predictions")
    args = p.parse_args()
    H._validate_args(p, args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = out / "predictions"
    store.mkdir(exist_ok=True)
    runs = C.load_runs(args.existing_dir)
    df, features, all_columns, plan = build_plan(args)
    wanted = args.models.split(",")
    names = {"patchtst": "PatchTST", "patchtst_long": f"PatchTST (L={args.long_context})", "informer": "Informer",
             "timesnet": "TimesNet", "gate": "GATE-GNN (adapted)"}
    info = []
    for item in plan if not args.report_only else []:
        D = prepare_fold(args, all_columns, item)
        j = D["keep_f"].index("ili_current")
        for seed in args.seeds_list:
            for key in wanted:
                f = store / f"{key}__{D['label']}__{seed}.npy"
                if f.exists():
                    continue
                t0 = time.time()
                H.set_seed(seed)
                if key == "patchtst":
                    pred, n = fit_wrapped(key, lambda L, F, h: build_patchtst(L, F, h, j), D, args, seed)
                elif key == "patchtst_long":
                    DL = long_context_fold(args, features, item, D, args.long_context)
                    pred, n = fit_wrapped(key, lambda L, F, h: build_patchtst(L, F, h, 0), DL, args, seed)
                elif key == "informer":
                    pred, n = fit_wrapped(key, lambda L, F, h: build_informer(L, F, h, args.reporting_delay_weeks),
                                          D, args, seed)
                elif key == "timesnet":
                    pred, n = fit_wrapped(key, lambda L, F, h: build_timesnet(L, F, h, args.reporting_delay_weeks),
                                          D, args, seed)
                else:
                    pred, n = run_gate(D, args, seed)
                np.save(f, pred)
                tf.keras.backend.clear_session()
                info.append({"model": names[key], "fold": D["label"], "seed": seed, "parameters": int(n),
                             "fit_seconds": time.time() - t0, "rmse": H.rmse_fast(D["test"].y, pred)})
                print(f"{names[key]:20s} fold {D['label']} seed {seed}  RMSE {info[-1]['rmse']:.4f} "
                      f"({info[-1]['fit_seconds']:.0f}s)", flush=True)
    if info:
        pd.DataFrame(info).to_csv(out / "recent_by_run.csv", index=False)
    report(args, runs, store, wanted, names, out)


def report(args, runs, store, wanted, names, out):
    def getter(key):
        def get(r):
            f = store / f"{key}__{r['fold']}__{r['seed']}.npy"
            x = np.load(f)
            if x.shape != r["test_y"].shape:
                raise SystemExit(f"{f}: shape {x.shape} does not match the main run {r['test_y'].shape}; "
                                 "use the same data and flags for both scripts.")
            return x
        return get

    reference = "HATCN-Ensemble"
    models = {names[k]: getter(k) for k in wanted if all((store / f"{k}__{r['fold']}__{r['seed']}.npy").exists()
                                                         for r in runs)}
    for extra in ("HATCN-AF", "HATCN-R", "LSTM", "Ridge", "Random Forest", "Random Forest (tuned)",
                  "FluSight-style persistence (proxy)"):
        if all(extra in r["test"] for r in runs):
            models[extra] = lambda r, e=extra: r["test"][e]
    ref = C.pooled_by_seed(runs, lambda r: r["test"][reference])
    ref_loss, origin, ref_rmse, ref_sd = C.seed_mean_loss(ref)
    rows = []
    for name, get in models.items():
        by = C.pooled_by_seed(runs, get)
        loss, _, rmse, sd = C.seed_mean_loss(by)
        m = np.isfinite(loss)                    # graph models lack dates with a missing region
        t = C.paired_from_losses(ref_loss[m], loss[m], origin[m], args.horizon, args.bootstrap, args.block_weeks)
        rows.append({"model": name, "rmse_mean": rmse, "rmse_sd": sd,
                     "coverage_of_test_windows": float(m.mean()), "ensemble_minus_model": t["rmse_difference"],
                     "ci_lower": t["ci_lower"], "ci_upper": t["ci_upper"], "p_boot": t["p_boot"], "p_dm": t["p_dm"]})
    res = pd.DataFrame(rows)
    res["p_boot_holm"], res["p_dm_holm"] = H.holm_adjust(res.p_boot), H.holm_adjust(res.p_dm)
    res = pd.concat([pd.DataFrame([{"model": reference, "rmse_mean": ref_rmse, "rmse_sd": ref_sd,
                                    "coverage_of_test_windows": 1.0}]), res]).sort_values("rmse_mean")
    res.to_csv(out / "recent_vs_ensemble.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
