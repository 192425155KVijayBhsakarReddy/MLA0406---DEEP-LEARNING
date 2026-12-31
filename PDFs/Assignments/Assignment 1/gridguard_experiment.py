"""
MLA04 / MLA0406 - Deep Learning | Assignment 1 - CO1
GridGuard Smart Grid Transformer Fault Prediction
From-scratch zero-dependency Python implementation (stdlib only).

Runs all 6 experiments from Task 8.3 with SEED = 42:
  1. Constant-probability Bernoulli MLE null baseline
  2. Strategy comparison: S1 (LogReg), S2 (2-Layer MLP), S3 (3-Layer MLP + Momentum + L2)
  3. Batch-size ablation: B = 1680 (Batch GD), 64, 32, 1 (Pure SGD)
  4. Learning-rate sensitivity: lr = 0.001, 0.01, 0.08, 0.50
  5. Curse of dimensionality: d = 12, 32, 62 (m = 1,200)
  6. Day-4 Heatwave surge stress test (unadapted vs. mixed fine-tune + threshold 0.35)
"""

import json
import math
import os
import random
import time

SEED = 42


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def bce_loss(probs, y):
    eps = 1e-12
    return -sum(
        t * math.log(max(eps, min(1.0 - eps, p)))
        + (1.0 - t) * math.log(max(eps, min(1.0 - eps, 1.0 - p)))
        for p, t in zip(probs, y)
    ) / len(y)


def roc_auc(probs, y):
    """Exact Mann-Whitney U statistic ROC-AUC (handles ties with average rank)."""
    pairs = sorted(zip(probs, y), key=lambda x: x[0])
    n = len(pairs)
    n_pos = sum(y)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def classification_metrics(probs, y, threshold=0.5):
    tp = fp = tn = fn = 0
    for p, t in zip(probs, y):
        pred = 1 if p >= threshold else 0
        if pred == 1 and t == 1:
            tp += 1
        elif pred == 1 and t == 0:
            fp += 1
        elif pred == 0 and t == 0:
            tn += 1
        else:
            fn += 1
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "bce": round(bce_loss(probs, y), 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "auc": round(roc_auc(probs, y), 4),
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def generate_scada_dataset(n=2400, d=12, noise_std=0.35, shift_temp=0.0, shift_load=0.0, seed=SEED):
    """
    Synthesises multi-sensor SCADA telemetry for distribution transformers.
    First 12 features carry physical signal (thermal, load, harmonics, dissolved gases, etc.).
    Any extra features (d > 12) are pure Gaussian noise (for curse-of-dimensionality tests).
    """
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        oil_temp = rng.gauss(shift_temp, 1.0)
        winding_temp = 0.7 * oil_temp + rng.gauss(0.0, 0.7)
        load_curr = rng.gauss(shift_load, 1.0)
        harmonics = rng.gauss(0.0, 1.0)
        h2 = rng.gauss(0.0, 1.0)
        ch4 = rng.gauss(0.0, 1.0)
        c2h2 = rng.gauss(0.0, 1.0)
        humidity = rng.gauss(0.0, 1.0)
        amb_temp = 0.5 * oil_temp + rng.gauss(shift_temp, 0.8)
        tap_pos = rng.gauss(0.0, 1.0)
        oil_level = rng.gauss(0.0, 1.0)
        vibration = rng.gauss(0.0, 1.0)

        base = [
            oil_temp, winding_temp, load_curr, harmonics,
            h2, ch4, c2h2, humidity,
            amb_temp, tap_pos, oil_level, vibration,
        ]
        if d > 12:
            base.extend(rng.gauss(0.0, 1.0) for _ in range(d - 12))

        # Underlying fault log-odds with non-linear interactions
        logit = (
            -1.45
            + 0.85 * oil_temp
            + 0.75 * load_curr
            + 0.55 * h2
            + 0.50 * c2h2
            + 0.45 * (oil_temp * load_curr)
            + 0.40 * (h2 * c2h2)
            + 0.30 * abs(harmonics)
            - 0.25 * oil_level
            + 0.25 * vibration
            + rng.gauss(0.0, noise_std * 2.5)
        )
        p_fault = sigmoid(logit)
        label = 1 if rng.random() < p_fault else 0

        # Add measurement noise to observed sensors
        noisy = [v + rng.gauss(0.0, noise_std) for v in base]
        X.append(noisy)
        y.append(label)
    return X, y


def fit_standardiser(X_train):
    d = len(X_train[0])
    n = len(X_train)
    means = [sum(row[j] for row in X_train) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in X_train) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return means, stds


def apply_standardiser(X, means, stds):
    return [[(v - means[j]) / stds[j] for j, v in enumerate(row)] for row in X]


def count_params(sizes):
    return sum(sizes[k] * sizes[k + 1] + sizes[k + 1] for k in range(len(sizes) - 1))


def forward_network(layers, x):
    acts, cur = [x], x
    for l_idx, (W, b) in enumerate(layers):
        is_last = l_idx == len(layers) - 1
        nxt = []
        for o in range(len(b)):
            z = b[o] + sum(W[o][i] * cur[i] for i in range(len(cur)))
            if is_last:
                nxt.append(sigmoid(z))
            else:
                nxt.append(math.tanh(max(-20.0, min(20.0, z))))
        acts.append(nxt)
        cur = nxt
    return acts


def predict_proba(layers, X):
    return [forward_network(layers, x)[-1][0] for x in X]


def train_mlp(
    X_tr,
    y_tr,
    hidden=(16,),
    epochs=30,
    lr=0.06,
    batch_size=32,
    momentum=0.0,
    l2=0.0,
    seed=SEED,
    init_layers=None,
):
    rng = random.Random(seed)
    d = len(X_tr[0])
    sizes = [d] + list(hidden) + [1]

    if init_layers is not None:
        layers = [
            ([[v for v in row] for row in W], [v for v in b])
            for W, b in init_layers
        ]
    else:
        layers = [
            (
                [
                    [rng.gauss(0.0, math.sqrt(1.0 / sizes[k])) for _ in range(sizes[k])]
                    for _ in range(sizes[k + 1])
                ],
                [0.0] * sizes[k + 1],
            )
            for k in range(len(sizes) - 1)
        ]

    vel_W = [[[0.0] * sizes[k] for _ in range(sizes[k + 1])] for k in range(len(sizes) - 1)]
    vel_b = [[0.0] * sizes[k + 1] for k in range(len(sizes) - 1)]

    idxs = list(range(len(X_tr)))
    loss_history = []
    t0 = time.perf_counter()

    for _ in range(epochs):
        rng.shuffle(idxs)
        for start in range(0, len(idxs), batch_size):
            batch = idxs[start : start + batch_size]
            bs = len(batch)
            gW = [[[0.0] * sizes[k] for _ in range(sizes[k + 1])] for k in range(len(sizes) - 1)]
            gb = [[0.0] * sizes[k + 1] for k in range(len(sizes) - 1)]

            for idx in batch:
                acts = forward_network(layers, X_tr[idx])
                delta = [acts[-1][0] - y_tr[idx]]  # BCE + sigmoid derivative
                for l_idx in range(len(layers) - 1, -1, -1):
                    W, b = layers[l_idx]
                    prev_a = acts[l_idx]
                    for o in range(len(b)):
                        gb[l_idx][o] += delta[o]
                        for i in range(len(prev_a)):
                            gW[l_idx][o][i] += delta[o] * prev_a[i]
                    if l_idx > 0:
                        delta = [
                            sum(W[o][i] * delta[o] for o in range(len(b))) * (1.0 - prev_a[i] ** 2)
                            for i in range(len(prev_a))
                        ]

            for l_idx, (W, b) in enumerate(layers):
                for o in range(len(b)):
                    for i in range(len(W[o])):
                        grad = gW[l_idx][o][i] / bs + l2 * W[o][i]
                        vel_W[l_idx][o][i] = momentum * vel_W[l_idx][o][i] + grad
                        W[o][i] -= lr * vel_W[l_idx][o][i]
                    gb_avg = gb[l_idx][o] / bs
                    vel_b[l_idx][o] = momentum * vel_b[l_idx][o] + gb_avg
                    b[o] -= lr * vel_b[l_idx][o]

        loss_history.append(round(bce_loss(predict_proba(layers, X_tr), y_tr), 4))

    runtime = round(time.perf_counter() - t0, 3)
    return layers, loss_history, runtime, count_params(sizes)


def main():
    # 1. Generate dataset & chronological split (70% / 15% / 15%)
    X_all, y_all = generate_scada_dataset(n=2400, d=12, noise_std=0.35, seed=SEED)
    n_tr, n_val = 1680, 360
    X_tr_raw, y_tr = X_all[:n_tr], y_all[:n_tr]
    X_val_raw, y_val = X_all[n_tr : n_tr + n_val], y_all[n_tr : n_tr + n_val]
    X_te_raw, y_te = X_all[n_tr + n_val :], y_all[n_tr + n_val :]

    means, stds = fit_standardiser(X_tr_raw)
    X_tr = apply_standardiser(X_tr_raw, means, stds)
    X_val = apply_standardiser(X_val_raw, means, stds)
    X_te = apply_standardiser(X_te_raw, means, stds)

    p_mle = sum(y_tr) / len(y_tr)
    mle_bce = bce_loss([p_mle] * len(y_tr), y_tr)
    results = {
        "seed": SEED,
        "dataset": {"total": len(X_all), "train": n_tr, "val": n_val, "test": len(X_te)},
        "mle_baseline": {"p_mle": round(p_mle, 4), "train_bce": round(mle_bce, 4)},
    }
    print(f"=== MLE Null Baseline === p_MLE={p_mle:.4f}, BCE={mle_bce:.4f}")

    # 2. Main Strategy Benchmark (30 epochs, B=32)
    configs = [
        ("S1_LogReg", (), 0.08, 0.0, 0.001),
        ("S2_2Layer_MLP", (16,), 0.08, 0.0, 0.0),
        ("S3_3Layer_MLP", (24, 12), 0.06, 0.85, 0.001),
    ]
    trained_models = {}
    results["strategies"] = {}
    print("\n=== Main Strategy Benchmark (Test Set, t=0.50) ===")
    for name, hidden, lr, mom, l2 in configs:
        layers, hist, runtime, params = train_mlp(
            X_tr, y_tr, hidden=hidden, epochs=30, lr=lr, batch_size=32,
            momentum=mom, l2=l2, seed=SEED,
        )
        trained_models[name] = layers
        val_m = classification_metrics(predict_proba(layers, X_val), y_val)
        test_m = classification_metrics(predict_proba(layers, X_te), y_te)
        results["strategies"][name] = {
            "params": params,
            "runtime_s": runtime,
            "train_bce": hist[-1],
            "val_bce": val_m["bce"],
            "test": test_m,
            "loss_history": hist,
        }
        print(
            f"  {name:14s} | params={params:3d} | t={runtime:.3f}s | "
            f"trL={hist[-1]:.4f} valL={val_m['bce']:.4f} teL={test_m['bce']:.4f} | "
            f"Acc={test_m['accuracy']:.4f} Rec={test_m['recall']:.4f} "
            f"F1={test_m['f1']:.4f} AUC={test_m['auc']:.4f}"
        )

    # 3. Batch-Size Ablation (2-Layer MLP, H=16, 20 epochs)
    results["batch_ablation"] = {}
    print("\n=== Batch-Size Ablation (2-Layer MLP, H=16, 20 epochs) ===")
    for bs in [1680, 64, 32, 1]:
        layers, hist, runtime, _ = train_mlp(
            X_tr, y_tr, hidden=(16,), epochs=20, lr=0.06, batch_size=bs, seed=SEED,
        )
        test_m = classification_metrics(predict_proba(layers, X_te), y_te)
        results["batch_ablation"][f"B={bs}"] = {
            "runtime_s": runtime,
            "final_train_bce": hist[-1],
            "test": test_m,
        }
        print(
            f"  B={bs:4d} | t={runtime:.3f}s | trL={hist[-1]:.4f} | "
            f"Acc={test_m['accuracy']:.4f} F1={test_m['f1']:.4f} AUC={test_m['auc']:.4f}"
        )

    # 4. Learning-Rate Sensitivity (2-Layer MLP, 20 epochs, B=32)
    results["lr_sensitivity"] = {}
    print("\n=== Learning-Rate Sensitivity (2-Layer MLP, 20 epochs, B=32) ===")
    for lr in [0.001, 0.01, 0.08, 0.50]:
        layers, hist, runtime, _ = train_mlp(
            X_tr, y_tr, hidden=(16,), epochs=20, lr=lr, batch_size=32, seed=SEED,
        )
        test_m = classification_metrics(predict_proba(layers, X_te), y_te)
        results["lr_sensitivity"][f"lr={lr}"] = {
            "final_train_bce": hist[-1],
            "test": test_m,
        }
        print(
            f"  lr={lr:<5} | trL={hist[-1]:.4f} | "
            f"F1={test_m['f1']:.4f} AUC={test_m['auc']:.4f}"
        )

    # 5. Curse of Dimensionality (m=1,200, 2-Layer MLP, H=16, 25 epochs)
    results["curse_of_dimensionality"] = {}
    print("\n=== Curse of Dimensionality (m=1,200, H=16, 25 epochs) ===")
    for d in [12, 32, 62]:
        Xd, yd = generate_scada_dataset(n=1200, d=d, noise_std=0.35, seed=SEED)
        m_d, s_d = fit_standardiser(Xd[:840])
        Xd_tr = apply_standardiser(Xd[:840], m_d, s_d)
        Xd_val = apply_standardiser(Xd[840:1020], m_d, s_d)
        Xd_te = apply_standardiser(Xd[1020:], m_d, s_d)
        layers, hist, _, params = train_mlp(
            Xd_tr, yd[:840], hidden=(16,), epochs=25, lr=0.06, batch_size=32, seed=SEED,
        )
        val_m = classification_metrics(predict_proba(layers, Xd_val), yd[840:1020])
        test_m = classification_metrics(predict_proba(layers, Xd_te), yd[1020:])
        gap = round(val_m["bce"] - hist[-1], 4)
        results["curse_of_dimensionality"][f"d={d}"] = {
            "params": params,
            "train_bce": hist[-1],
            "val_bce": val_m["bce"],
            "val_train_gap": gap,
            "test_auc": test_m["auc"],
            "test_f1": test_m["f1"],
        }
        print(
            f"  d={d:2d} | params={params:4d} | trL={hist[-1]:.4f} valL={val_m['bce']:.4f} "
            f"gap={gap:+.4f} | AUC={test_m['auc']:.4f} F1={test_m['f1']:.4f}"
        )

    # 6. Day-4 Heatwave Surge Stress Test (n=600, shifted temps/load, 2.3x noise)
    X_hw_raw, y_hw = generate_scada_dataset(
        n=600, d=12, noise_std=0.80, shift_temp=1.1, shift_load=0.9, seed=SEED + 100
    )
    X_hw = apply_standardiser(X_hw_raw, means, stds)
    hw_fault_rate = sum(y_hw) / len(y_hw)
    results["heatwave_surge"] = {"fault_rate": round(hw_fault_rate, 4), "variants": {}}
    print(f"\n=== Day-4 Heatwave Surge (n=600, fault_rate={hw_fault_rate:.2%}) ===")
    for name in ["S1_LogReg", "S2_2Layer_MLP", "S3_3Layer_MLP"]:
        m_hw = classification_metrics(predict_proba(trained_models[name], X_hw), y_hw, 0.5)
        results["heatwave_surge"]["variants"][f"{name}_t0.50"] = m_hw
        print(
            f"  Unadapted {name:14s} (t=0.50) | BCE={m_hw['bce']:.4f} "
            f"Acc={m_hw['accuracy']:.4f} Rec={m_hw['recall']:.4f} "
            f"F1={m_hw['f1']:.4f} AUC={m_hw['auc']:.4f}"
        )

    s3_t35 = classification_metrics(predict_proba(trained_models["S3_3Layer_MLP"], X_hw), y_hw, 0.35)
    results["heatwave_surge"]["variants"]["S3_3Layer_MLP_t0.35"] = s3_t35
    print(
        f"  Unadapted S3_3Layer_MLP  (t=0.35) | BCE={s3_t35['bce']:.4f} "
        f"Acc={s3_t35['accuracy']:.4f} Rec={s3_t35['recall']:.4f} "
        f"F1={s3_t35['f1']:.4f} AUC={s3_t35['auc']:.4f}"
    )

    # Mixed-data fine-tuning adaptation (400 normal + 240 heatwave stress samples)
    X_adapt = X_tr[:400] + X_hw[:240]
    y_adapt = y_tr[:400] + y_hw[:240]
    adapted_s3, _, _, _ = train_mlp(
        X_adapt, y_adapt, hidden=(24, 12), epochs=12, lr=0.04, batch_size=32,
        momentum=0.85, l2=0.002, seed=SEED, init_layers=trained_models["S3_3Layer_MLP"],
    )
    ad_m = classification_metrics(predict_proba(adapted_s3, X_hw[240:]), y_hw[240:], 0.35)
    results["heatwave_surge"]["variants"]["Adapted_S3_t0.35"] = ad_m
    print(
        f"  Adapted   S3_3Layer_MLP  (t=0.35) | BCE={ad_m['bce']:.4f} "
        f"Acc={ad_m['accuracy']:.4f} Rec={ad_m['recall']:.4f} "
        f"F1={ad_m['f1']:.4f} AUC={ad_m['auc']:.4f}"
    )

    out_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gridguard_sim_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results -> {out_json}")


if __name__ == "__main__":
    main()
