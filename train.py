import argparse, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Path to CSV with target column")
    parser.add_argument("--target", type=str, required=True, help="Target column name")
    parser.add_argument("--out", type=str, default="model_bundle.pkl", help="Output model path")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    if args.target not in df.columns:
        raise SystemExit(f"Target column '{args.target}' not in CSV.")

    X = df.drop(columns=[args.target])
    y = df[args.target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.seed, stratify=y)
    model = RandomForestClassifier(n_estimators=200, random_state=args.seed)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Validation accuracy: {acc:.3f}")

    joblib.dump({"model": model, "feature_names": list(X.columns)}, args.out)
    print(f"Saved model to {args.out}")

if __name__ == "__main__":
    main()
