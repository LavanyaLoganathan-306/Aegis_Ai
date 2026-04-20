import os
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier
)
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# ✅ FIX 1: Dynamic absolute paths — works no matter where you run from
BASE_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_X_PATH = os.path.join(BASE_DIR, "data", "X.npy")
DATA_Y_PATH = os.path.join(BASE_DIR, "data", "y.npy")
MODEL_SAVE  = os.path.join(BASE_DIR, "models", "voice_model.pkl")
SCALER_SAVE = os.path.join(BASE_DIR, "models", "scaler.pkl")

RANDOM_STATE   = 42
EXPECTED_FEATS = 108


def load_data():
    print("\n📂 Loading data...")
    if not os.path.exists(DATA_X_PATH) or not os.path.exists(DATA_Y_PATH):
        raise FileNotFoundError(
            f"Could not find:\n  {DATA_X_PATH}\n  {DATA_Y_PATH}\n"
            "  Run dataset_builder.py first to generate feature arrays."
        )

    X = np.load(DATA_X_PATH)
    y = np.load(DATA_Y_PATH)

    print(f"   ✅ Loaded  X: {X.shape}  |  y: {y.shape}")
    print(f"   Class distribution → AI: {np.sum(y==0)}  Human: {np.sum(y==1)}")

    if X.shape[1] != EXPECTED_FEATS:
        print(f"\n   ⚠️  Feature mismatch! Got {X.shape[1]}, expected {EXPECTED_FEATS}.")
        print("      Re-run dataset_builder.py with the updated feature_extraction.py.\n")
        print("      Continuing anyway — accuracy may be affected.\n")

    return X, y


def augment_data(X, y, augment_factor=5, noise_level=0.01):
    print(f"\n🔀 Augmenting data (factor={augment_factor}, noise={noise_level})...")

    X_aug, y_aug = [X], [y]
    for _ in range(augment_factor):
        noise = np.random.normal(0, noise_level, X.shape).astype(np.float32)
        X_aug.append(X + noise)
        y_aug.append(y)

    X_out = np.vstack(X_aug)
    y_out = np.concatenate(y_aug)

    print(f"   Augmented  X: {X_out.shape}  |  y: {y_out.shape}")
    return X_out, y_out


def build_models():
    # Each pipeline has its own internal StandardScaler — no separate scaler needed
    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])

    gb = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_STATE
        ))
    ])

    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])

    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb), ("svm", svm)],
        voting="soft"
    )

    return {
        "RandomForest"        : rf,
        "GradientBoosting"    : gb,
        "SVM"                 : svm,
        "Ensemble (RF+GB+SVM)": ensemble
    }


def evaluate_models(models, X, y):
    print("\n📊 Cross-Validation Results (5-Fold Stratified):")
    print("─" * 52)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        results[name] = scores
        print(f"  {name:<25} {np.mean(scores)*100:.1f}% ± {np.std(scores)*100:.1f}%")

    best_name = max(results, key=lambda k: np.mean(results[k]))
    print(f"\n  ⭐ Best model: {best_name}  ({np.mean(results[best_name])*100:.1f}%)")
    return best_name


def train_and_save(models, best_name, X, y):
    print(f"\n🏋️  Training final model: {best_name} on full dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    best_model = models[best_name]
    best_model.fit(X_train, y_train)

    y_pred = best_model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n   Hold-out Test Accuracy: {acc*100:.1f}%")
    print("\n   Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["AI Voice", "Human Voice"],
        zero_division=0
    ))

    print("   Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"             Predicted AI  Predicted Human")
    print(f"  Actual AI      {cm[0][0]:<5}         {cm[0][1]}")
    print(f"  Actual Human   {cm[1][0]:<5}         {cm[1][1]}")

    # ✅ FIX 2: makedirs uses absolute BASE_DIR path
    os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)

    # ✅ FIX 3: Save only the pipeline (scaler is already inside it)
    # The pipeline already scales internally — no separate scaler.pkl needed
    joblib.dump(best_model, MODEL_SAVE)
    print(f"\n   ✅ Model saved  → {MODEL_SAVE}")

    # Save a standalone scaler fitted on full X (for predict.py raw feature input)
    scaler = StandardScaler()
    scaler.fit(X)
    joblib.dump(scaler, SCALER_SAVE)
    print(f"   ✅ Scaler saved → {SCALER_SAVE}")

    print("\n   ⚠️  NOTE: predict.py should NOT manually apply scaler.pkl before")
    print("      passing features into voice_model.pkl — the pipeline scales")
    print("      internally. Use scaler.pkl ONLY if you call a raw non-pipeline model.")

    return acc


def main():
    print("=" * 52)
    print("  AEGIS AI — Voice Classification Training")
    print(f"  Base dir: {BASE_DIR}")
    print("=" * 52)

    X, y   = load_data()
    X_aug, y_aug = augment_data(X, y, augment_factor=5, noise_level=0.01)
    models = build_models()

    best_name = evaluate_models(models, X_aug, y_aug)
    acc       = train_and_save(models, best_name, X_aug, y_aug)

    print("\n" + "=" * 52)
    if acc >= 0.85:
        print(f"  🎯 Target reached! Final accuracy: {acc*100:.1f}%")
    elif acc >= 0.70:
        print(f"  👍 Good start: {acc*100:.1f}% — add more samples to push higher")
    else:
        print(f"  ⚠️  Accuracy: {acc*100:.1f}% — add more data and re-run")
    print("=" * 52)


if __name__ == "__main__":
    main()