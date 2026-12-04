import argparse
import pandas as pd
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ids.preprocess import DATA_DIR, load_splits
from ids.evaluation import save_predictions, save_provenance
from ids.models import SRAIOTEnsemble
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import time
import joblib
import os

def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    return accuracy, sensitivity, specificity

def main():
    parser = argparse.ArgumentParser(description="Train on KDDTrain+ and evaluate on KDDTest+")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--train-fraction", type=float, default=1.0, help="Fraction of KDDTrain+; evaluate every KDDTest+ row")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, scaler, encoders = load_splits(
        args.data_dir, args.train_fraction, 42)
    print("按 KDDTrain+ / KDDTest+ 文件分别训练与评估。")
    print(f"训练集规模: {len(X_train)}, 测试集规模: {len(X_test)}")
    
    # 2. 初始化并训练模型
    ensemble = SRAIOTEnsemble()
    start_time = time.time()
    ensemble.train(X_train, y_train)
    print(f"训练完成，耗时: {time.time() - start_time:.2f}s")
    
    # 保存模型和预处理器以便仿真使用
    print("保存模型与预处理器中...")
    model_data = {
        'model': ensemble,
        'scaler': scaler,
        'encoders': encoders,
        'feature_cols': X_train.columns.tolist()
    }
    joblib.dump(model_data, args.output_dir / 'sraiot_ids_model.pkl')
    print("保存成功: results/sraiot_ids_model.pkl")
    
    # 3. 预测与评估
    print("正在对测试集进行预测...")
    y_pred_ensemble, individual_preds = ensemble.predict(X_test)
    knn_pred, svm_pred, ann_pred = individual_preds
    
    save_predictions(args.output_dir / "predictions.csv.gz", y_test, {
        "KNN": knn_pred, "SVM": svm_pred, "ANN": ann_pred, "Ensemble": y_pred_ensemble})

    save_provenance(args.output_dir / "predictions.csv.gz", args.data_dir, len(X_train), len(X_test), args.train_fraction)

    # 4. 输出结果
    results = []
    for name, pred in [("KNN", knn_pred), ("SVM", svm_pred), ("ANN", ann_pred), ("Ensemble", y_pred_ensemble)]:
        acc, sens, spec = calculate_metrics(y_test, pred)
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Sensitivity": sens,
            "Specificity": spec
        })
        
    results_df = pd.DataFrame(results)
    print("\n--- 实验结果对比 ---")
    print(results_df.to_string(index=False))
    
    # 打印集成模型的详细混淆矩阵
    print("\n--- 集成模型混淆矩阵 ---")
    print(confusion_matrix(y_test, y_pred_ensemble))

if __name__ == "__main__":
    main()
