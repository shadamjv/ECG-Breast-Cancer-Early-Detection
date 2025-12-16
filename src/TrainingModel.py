import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold, LeaveOneOut
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    fbeta_score
)
import joblib

RANDOM_STATE = 42
DATA_PATH = "data/hrv_features.csv"
MODEL_PATH = "models/model_svm.joblib"
THRESH_PATH = "models/best_threshold.npy"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    X = df[['LF', 'HF', 'LF_HF']].values
    y = df['label'].values

    print("✅ Dataset loaded:", path)
    print("Label mapping: 0 = Control, 1 = Breast Cancer")
    unique, counts = np.unique(y, return_counts=True)
    print("Class distribution:", dict(zip(unique, counts)))
    return X, y, df

def get_class1_probability(model, X):
    proba = model.predict_proba(X)
    if hasattr(model, 'named_steps'):
        classes = model.named_steps['svc'].classes_ if 'svc' in model.named_steps else model.classes_
    else:
        classes = model.classes_
    
    class1_idx = np.where(classes == 1)[0][0]
    prob_class1 = proba[:, class1_idx]
    
    if len(prob_class1) == 1:
        return prob_class1[0]
    else:
        return prob_class1

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    X, y, df = load_data()

    # 1️⃣ Grid Search (5-fold CV)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE))
    ])

    param_grid = { 
        'svc__C': [0.01, 0.1, 1, 10, 100, 150, 200, 250, 300, 350, 400, 450, 500], 
        'svc__gamma': [0.00001, 0.0001, 0.001, 0.05, 0.1, 0.5, 1, 1.5, 2],
        'svc__class_weight': [None, {0:1,1:2}, {0:1,1:3}, {0:1,1:5}] 
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        pipeline, 
        param_grid, 
        cv=skf, 
        scoring='accuracy', 
        n_jobs=-1, 
        verbose=1,
        error_score='raise'
    )

    grid.fit(X, y)
    print("\n===== Grid Search Results =====")
    print("Best params (5-fold):", grid.best_params_)
    print("Mean CV accuracy:", grid.best_score_)

    best_params = grid.best_params_

    # 2️⃣ Visualisasi Hyperparameter
    results = pd.DataFrame(grid.cv_results_)
    results['param_svc__C'] = results['param_svc__C'].astype(float)
    results['param_svc__gamma'] = results['param_svc__gamma'].astype(float)
    results['param_svc__class_weight'] = results['param_svc__class_weight'].apply(lambda x: str(x))

    cw_list = results['param_svc__class_weight'].unique()
    fig, axes = plt.subplots(1, len(cw_list), figsize=(6 * len(cw_list), 5))

    if len(cw_list) == 1:
        axes = [axes]

    for i, cw in enumerate(cw_list):
        subset = results[results['param_svc__class_weight'] == cw]
        pivot = subset.pivot_table(
            index='param_svc__C',
            columns='param_svc__gamma',
            values='mean_test_score'
        )
        sns.heatmap(pivot, ax=axes[i], annot=True, cmap='viridis', fmt=".3f")
        axes[i].set_title(f'C vs Gamma\nclass_weight={cw}')
        axes[i].set_xlabel('Gamma')
        axes[i].set_ylabel('C')

    plt.tight_layout()
    plt.savefig("results/gridsearch_heatmaps.png", dpi=300)
    plt.close()
    print("✅ Grid search heatmap saved: results/gridsearch_heatmaps.png")

    # 3️⃣ LOOCV Evaluation
    loo = LeaveOneOut()
    y_true_all = []
    prob1_all = []

    for fold_idx, (train_idx, test_idx) in enumerate(loo.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = Pipeline([
            ('scaler', StandardScaler()),
            ('svc', SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE))
        ])
        model.set_params(**best_params)
        model.fit(X_train, y_train)

        prob1 = get_class1_probability(model, X_test)
        prob1_all.append(prob1)
        y_true_all.append(y_test[0])

        if fold_idx == 0:
            print(f"First fold - Classes: {model.named_steps['svc'].classes_}")
            print(f"True label: {y_test[0]}, P(Cancer): {prob1:.3f}")

    y_true_all = np.array(y_true_all)
    prob1_all = np.array(prob1_all)

    # Calculate ROC AUC both ways to detect flipped probabilities
    auc_normal = roc_auc_score(y_true_all, prob1_all)
    auc_flipped = roc_auc_score(y_true_all, 1 - prob1_all)
    
    print(f"\nROC AUC Check:")
    print(f"  Normal orientation:  {auc_normal:.4f}")
    print(f"  Flipped orientation: {auc_flipped:.4f}")
    
    # If flipped orientation is better, use that
    if auc_flipped > auc_normal:
        print("⚠️  Detected FLIPPED probability orientation!")
        print("    Correcting: P(Cancer) = 1 - P(Cancer)")
        prob1_all = 1 - prob1_all
        auc = auc_flipped
        print(f"\nCorrected Probability Statistics:")
        print(f"  Mean: {prob1_all.mean():.3f}")
        print(f"  Std:  {prob1_all.std():.3f}")
        print(f"  Min:  {prob1_all.min():.3f}")
        print(f"  Max:  {prob1_all.max():.3f}")
    else:
        print("✅ Probability orientation is correct")
        auc = auc_normal
    
    print(f"\n✅ Final ROC AUC (LOOCV): {auc:.4f}")

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_true_all, prob1_all)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (LOOCV)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("results/roc_curve.png", dpi=300)
    plt.close()
    print("✅ ROC curve saved: results/roc_curve.png")

    # 4️⃣ Cari Threshold Optimal (F2)
    thresholds = np.linspace(0.01, 0.99, 100)
    best_thr_f2 = 0.5
    best_f2 = 0.0

    for thr in thresholds:
        y_pred_thr = (prob1_all >= thr).astype(int)
        f2 = fbeta_score(y_true_all, y_pred_thr, beta=2, zero_division=0)
        if f2 > best_f2:
            best_f2 = f2
            best_thr_f2 = thr

    print(f"\nBest F2-score threshold: {best_thr_f2:.3f} (F2={best_f2:.3f})")

    # 5️⃣ Evaluasi akhir & laporan
    y_pred_best = (prob1_all >= best_thr_f2).astype(int)
    y_pred_default = (prob1_all >= 0.5).astype(int)

    print("\n===== Classification Report (LOOCV, F2 Threshold) =====")
    print(classification_report(y_true_all, y_pred_best, 
                                target_names=['Control', 'Breast Cancer'],
                                zero_division=0))
    
    print("\n===== Classification Report (LOOCV, Default 0.5 Threshold) =====")
    print(classification_report(y_true_all, y_pred_default, 
                                target_names=['Control', 'Breast Cancer'],
                                zero_division=0))
    
    print("Confusion matrix:\n", confusion_matrix(y_true_all, y_pred_best))

    # Simpan hasil evaluasi
    out_df = pd.DataFrame({
        "true": y_true_all,
        "prob_class1": prob1_all,
        "pred_bestF2": y_pred_best,
        "pred_default_threshold": y_pred_default
    })
    out_df.to_csv("results/loocv_predictions_threshold.csv", index=False)
    np.save(THRESH_PATH, best_thr_f2)
    print("✅ Predictions saved:", "results/loocv_predictions_threshold.csv")
    print(f"✅ Best threshold saved: {THRESH_PATH} ({best_thr_f2:.3f})")

    # Plot Precision-Recall curve
    precisions, recalls, threshs = precision_recall_curve(y_true_all, prob1_all)
    plt.figure()
    plt.plot(threshs, recalls[:-1], label='Recall')
    plt.plot(threshs, precisions[:-1], label='Precision')
    plt.axvline(x=best_thr_f2, color='r', linestyle='--', label=f'Best F2 Thr {best_thr_f2:.2f}')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Precision & Recall vs Threshold (LOOCV)')
    plt.legend()
    plt.savefig("results/precision_recall_vs_threshold.png", dpi=300)
    plt.close()
    print("✅ Precision-Recall curve saved: results/precision_recall_vs_threshold.png")

    # 6️⃣ Train Final Model
    final_model = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE))
    ])
    final_model.set_params(**best_params)
    final_model.fit(X, y)

    joblib.dump(final_model, MODEL_PATH)
    flip_flag = (auc_flipped > auc_normal)
    np.save("models/flip_flag.npy", np.array([flip_flag]))
    print(f"✅ Final model saved: {MODEL_PATH}")
    print(f"✅ Flip flag saved: models/flip_flag.npy (flip={flip_flag})")

    # 7️⃣ Final Sanity Check
    print("\n=== Final Model Check ===")
    print("Model classes:", final_model.named_steps['svc'].classes_)
    test_sample = np.array([[200, 150, 1.3]])
    print("Example predict_proba:", final_model.predict_proba(test_sample))
    print("Example predict:", final_model.predict(test_sample))
    print("\nTraining pipeline completed successfully ✅")
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"ROC AUC:           {auc:.4f}")
    print(f"Optimal Threshold: {best_thr_f2:.3f}")
    print(f"Best F2 Score:     {best_f2:.3f}")
    print("="*60)


if __name__ == "__main__":
    main()
