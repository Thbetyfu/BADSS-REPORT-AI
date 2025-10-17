"""
Script evaluasi model FER2013 dalam format ONNX
Menghasilkan metrik akurasi, F1, confusion matrix, dan classification report
"""

import argparse
import json
import time
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)

# Mapping kelas ke nama emosi
EMOTION_NAMES = {
    0: 'Angry',
    1: 'Disgust', 
    2: 'Fear',
    3: 'Happy',
    4: 'Sad',
    5: 'Surprise',
    6: 'Neutral'
}

def load_fer2013_test_split(csv_path, seed=42, test_ratio=0.1):
    """
    Load FER2013 dataset dan ambil test split yang sama seperti prepare_fer2013.py
    """
    print(f"📂 Loading dataset dari: {csv_path}")
    
    if not pathlib.Path(csv_path).exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    if 'emotion' not in df.columns or 'pixels' not in df.columns:
        raise ValueError("Dataset harus memiliki kolom 'emotion' dan 'pixels'")
    
    print(f"📊 Total samples: {len(df)}")
    
    # Reproduksi split yang sama dengan prepare_fer2013.py
    from sklearn.model_selection import train_test_split
    
    labels = df['emotion'].values
    X = np.arange(len(labels))
    
    # Split pertama: train vs (val+test)
    train_ratio = 0.8
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, labels, test_size=(1-train_ratio), random_state=seed, stratify=labels
    )
    
    # Split kedua: val vs test
    val_ratio = 0.1
    val_size = val_ratio/(val_ratio+test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=1-val_size, random_state=seed, stratify=y_tmp
    )
    
    # Ambil data test
    test_df = df.iloc[X_test].copy()
    
    print(f"🎯 Test split: {len(test_df)} samples")
    print(f"📋 Distribusi kelas test:")
    for emotion_id in sorted(test_df['emotion'].unique()):
        count = (test_df['emotion'] == emotion_id).sum()
        pct = count / len(test_df) * 100
        print(f"  {EMOTION_NAMES[emotion_id]:>10}: {count:>4} samples ({pct:>5.1f}%)")
    
    return test_df

def preprocess_images(df, subset=None):
    """
    Preprocess images dari string pixels ke array numpy
    """
    if subset and subset < len(df):
        df = df.sample(n=subset, random_state=42).copy()
        print(f"🔄 Menggunakan subset: {len(df)} samples untuk testing")
    
    print("🔄 Preprocessing images...")
    
    images = []
    labels = []
    
    for idx, row in df.iterrows():
        # Parse pixel string menjadi array
        pixel_str = row['pixels']
        pixels = np.array([int(p) for p in pixel_str.split()], dtype=np.float32)
        
        # Reshape ke 48x48 dan normalize ke [0,1]
        image = pixels.reshape(48, 48) / 255.0
        
        # Add channel dimension: (1, 48, 48)
        image = np.expand_dims(image, axis=0)
        
        images.append(image)
        labels.append(row['emotion'])
    
    # Stack menjadi batch: (N, 1, 48, 48)
    images = np.stack(images, axis=0).astype(np.float32)
    labels = np.array(labels, dtype=np.int64)
    
    print(f"✅ Preprocessed: {images.shape} images, {labels.shape} labels")
    return images, labels

def load_onnx_model(onnx_path):
    """
    Load model ONNX dan buat inference session
    """
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("ONNX Runtime diperlukan. Install dengan: pip install onnxruntime")
    
    if not pathlib.Path(onnx_path).exists():
        raise FileNotFoundError(f"Model ONNX tidak ditemukan: {onnx_path}")
    
    print(f"🤖 Loading ONNX model: {onnx_path}")
    
    # Buat inference session
    session = ort.InferenceSession(onnx_path)
    
    # Info model
    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]
    
    print(f"📥 Input: {input_info.name} {input_info.shape} {input_info.type}")
    print(f"📤 Output: {output_info.name} {output_info.shape} {output_info.type}")
    
    return session

def run_inference(session, images, batch_size=32):
    """
    Jalankan inference dengan batching
    """
    print(f"🚀 Running inference dengan batch_size={batch_size}...")
    
    predictions = []
    inference_times = []
    
    input_name = session.get_inputs()[0].name
    
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        
        # Measure inference time
        start_time = time.time()
        outputs = session.run(None, {input_name: batch})
        end_time = time.time()
        
        batch_time = (end_time - start_time) * 1000  # ms
        inference_times.append(batch_time)
        
        # Get predictions (logits to class predictions)
        logits = outputs[0]
        batch_preds = np.argmax(logits, axis=1)
        predictions.extend(batch_preds)
    
    predictions = np.array(predictions)
    avg_time_per_image = np.mean(inference_times) / batch_size
    
    print(f"⏱️  Average inference time: {avg_time_per_image:.2f} ms per image")
    
    return predictions, avg_time_per_image

def calculate_metrics(y_true, y_pred):
    """
    Hitung berbagai metrik evaluasi
    """
    print("📊 Calculating metrics...")
    
    # Metrik utama
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    macro_precision = precision_score(y_true, y_pred, average='macro')
    macro_recall = recall_score(y_true, y_pred, average='macro')
    
    # Per-class metrics
    class_report = classification_report(
        y_true, y_pred, 
        target_names=[EMOTION_NAMES[i] for i in range(7)],
        output_dict=True
    )
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    metrics = {
        'accuracy': float(accuracy),
        'macro_f1': float(macro_f1),
        'macro_precision': float(macro_precision),
        'macro_recall': float(macro_recall),
        'num_test_samples': int(len(y_true))
    }
    
    print(f"🎯 Results:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Macro F1: {macro_f1:.4f}")
    print(f"  Macro Precision: {macro_precision:.4f}")
    print(f"  Macro Recall: {macro_recall:.4f}")
    
    return metrics, class_report, cm

def save_confusion_matrix(cm, output_dir):
    """
    Simpan confusion matrix sebagai CSV dan PNG
    """
    output_dir = pathlib.Path(output_dir)
    
    # Save as CSV
    cm_df = pd.DataFrame(cm, 
                        index=[EMOTION_NAMES[i] for i in range(7)],
                        columns=[EMOTION_NAMES[i] for i in range(7)])
    csv_path = output_dir / "confusion_matrix.csv"
    cm_df.to_csv(csv_path)
    
    # Save as PNG
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[EMOTION_NAMES[i] for i in range(7)],
                yticklabels=[EMOTION_NAMES[i] for i in range(7)])
    plt.title('Confusion Matrix - FER2013 Test Set')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    png_path = output_dir / "confusion_matrix.png"
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"💾 Confusion matrix saved:")
    print(f"  📄 {csv_path}")
    print(f"  🖼️  {png_path}")

def check_acceptance_criteria(metrics, avg_inference_time):
    """
    Cek apakah hasil memenuhi acceptance criteria
    """
    print("\n" + "="*60)
    print("🎯 ACCEPTANCE CRITERIA CHECK")
    print("="*60)
    
    # Target criteria
    targets = {
        'macro_f1': 0.80,
        'accuracy': 0.85,
        'max_inference_time_ms': 200.0
    }
    
    results = {
        'macro_f1': metrics['macro_f1'] >= targets['macro_f1'],
        'accuracy': metrics['accuracy'] >= targets['accuracy'],
        'inference_time': avg_inference_time <= targets['max_inference_time_ms']
    }
    
    # Print results
    print(f"📊 Macro F1: {metrics['macro_f1']:.4f} (target: ≥{targets['macro_f1']}) {'✅' if results['macro_f1'] else '❌'}")
    print(f"📊 Accuracy: {metrics['accuracy']:.4f} (target: ≥{targets['accuracy']}) {'✅' if results['accuracy'] else '❌'}")
    print(f"⏱️  Inference: {avg_inference_time:.2f}ms (target: ≤{targets['max_inference_time_ms']}ms) {'✅' if results['inference_time'] else '❌'}")
    
    all_passed = all(results.values())
    print(f"\n🏆 Overall: {'PASSED' if all_passed else 'NEEDS IMPROVEMENT'} {'✅' if all_passed else '❌'}")
    
    if not all_passed:
        print("\n💡 Recommendations:")
        if not results['macro_f1'] or not results['accuracy']:
            print("  - Apply class weights (sudah ada di artifacts/class_weights.json)")
            print("  - Add data augmentation")
            print("  - Tune hyperparameters (learning rate, early stopping)")
        if not results['inference_time']:
            print("  - Optimize model (pruning, quantization)")
            print("  - Use smaller batch size")
    
    return all_passed, results

def main():
    parser = argparse.ArgumentParser(description='Evaluate FER2013 ONNX model')
    parser.add_argument('--csv', required=True, help='Path to fer2013.csv')
    parser.add_argument('--onnx', required=True, help='Path to ONNX model')
    parser.add_argument('--outdir', default='../artifacts/eval', help='Output directory')
    parser.add_argument('--subset', type=int, help='Use subset of test data for quick testing')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for inference')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = pathlib.Path(args.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🎬 Starting FER2013 ONNX Model Evaluation")
    print("="*60)
    
    try:
        # 1. Load test data
        test_df = load_fer2013_test_split(args.csv)
        
        # 2. Preprocess images
        images, labels = preprocess_images(test_df, args.subset)
        
        # 3. Load ONNX model
        session = load_onnx_model(args.onnx)
        
        # 4. Run inference
        predictions, avg_inference_time = run_inference(session, images, args.batch_size)
        
        # 5. Calculate metrics
        metrics, class_report, cm = calculate_metrics(labels, predictions)
        
        # 6. Add inference time to metrics
        metrics['avg_inference_time_ms_per_image'] = float(avg_inference_time)
        
        # 7. Save results
        print(f"\n💾 Saving results to: {output_dir}")
        
        # Save metrics.json
        with open(output_dir / "metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Save classification report
        with open(output_dir / "classification_report.json", 'w') as f:
            json.dump(class_report, f, indent=2)
        
        # Save confusion matrix
        save_confusion_matrix(cm, output_dir)
        
        # 8. Check acceptance criteria
        passed, results = check_acceptance_criteria(metrics, avg_inference_time)
        
        # 9. Save acceptance results
        acceptance_result = {
            'passed': bool(passed),
            'results': {k: bool(v) if isinstance(v, (bool, np.bool_)) else v for k, v in results.items()},
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open(output_dir / "acceptance_check.json", 'w') as f:
            json.dump(acceptance_result, f, indent=2)
        
        print(f"\n📋 Files created:")
        print(f"  📊 {output_dir}/metrics.json")
        print(f"  📄 {output_dir}/classification_report.json")
        print(f"  📊 {output_dir}/confusion_matrix.csv")
        print(f"  🖼️  {output_dir}/confusion_matrix.png")
        print(f"  ✅ {output_dir}/acceptance_check.json")
        
        print(f"\n🎉 Evaluation completed!")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        raise

if __name__ == "__main__":
    main()
