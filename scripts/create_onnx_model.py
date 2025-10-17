"""
Script untuk membuat model dummy ONNX sebagai contoh untuk testing evaluasi
Atau template untuk mengekspor model PyTorch/TensorFlow ke ONNX
"""

import torch
import torch.nn as nn
import numpy as np
import pathlib

class SimpleFER2013Model(nn.Module):
    """
    Model CNN sederhana untuk FER2013 (48x48 grayscale -> 7 classes)
    """
    def __init__(self):
        super(SimpleFER2013Model, self).__init__()
        
        # Feature extractor
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 48x48
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 24x24
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 24x24
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 12x12
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # 12x12
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 6x6
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),  # 6x6
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),  # 3x3
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 3 * 3, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 7)  # 7 emotion classes
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return x

def create_dummy_model():
    """
    Buat model dummy dengan weights random untuk testing
    """
    print("🤖 Creating dummy FER2013 model...")
    
    model = SimpleFER2013Model()
    model.eval()
    
    # Initialize dengan weights yang agak masuk akal
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)
    
    return model

def export_to_onnx(model, output_path):
    """
    Export PyTorch model ke ONNX format
    """
    print(f"📤 Exporting model to ONNX: {output_path}")
    
    # Dummy input untuk tracing
    dummy_input = torch.randn(1, 1, 48, 48)
    
    # Export ke ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✅ ONNX model saved: {output_path}")

def verify_onnx_model(onnx_path):
    """
    Verify ONNX model dapat diload dan dijalankan
    """
    try:
        import onnxruntime as ort
        
        print(f"🔍 Verifying ONNX model: {onnx_path}")
        
        # Load model
        session = ort.InferenceSession(str(onnx_path))
        
        # Get input/output info
        input_info = session.get_inputs()[0]
        output_info = session.get_outputs()[0]
        
        print(f"📥 Input: {input_info.name} {input_info.shape} {input_info.type}")
        print(f"📤 Output: {output_info.name} {output_info.shape} {output_info.type}")
        
        # Test inference
        dummy_input = np.random.randn(2, 1, 48, 48).astype(np.float32)
        outputs = session.run(None, {input_info.name: dummy_input})
        
        print(f"🧪 Test inference output shape: {outputs[0].shape}")
        print(f"✅ ONNX model verification passed!")
        
        return True
        
    except ImportError:
        print("⚠️  ONNX Runtime tidak tersedia untuk verifikasi")
        return False
    except Exception as e:
        print(f"❌ ONNX verification failed: {e}")
        return False

def pytorch_to_onnx_template():
    """
    Template untuk mengekspor model PyTorch yang sudah dilatih ke ONNX
    """
    template_code = '''
# Template untuk export model PyTorch ke ONNX
import torch
import torch.nn as nn

def export_trained_model_to_onnx(model_path, onnx_output_path):
    """
    Export model PyTorch yang sudah dilatih ke ONNX
    
    Args:
        model_path: Path ke file .pth/.pt model
        onnx_output_path: Path output file .onnx
    """
    
    # 1. Load model architecture (sesuaikan dengan model Anda)
    # model = YourModelClass()  # Ganti dengan class model Anda
    
    # 2. Load trained weights
    # model.load_state_dict(torch.load(model_path, map_location='cpu'))
    # model.eval()
    
    # 3. Dummy input untuk tracing (sesuaikan dengan input model)
    dummy_input = torch.randn(1, 1, 48, 48)  # (batch, channel, height, width)
    
    # 4. Export ke ONNX
    torch.onnx.export(
        model,
        dummy_input,
        onnx_output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        },
        verbose=True
    )
    
    print(f"✅ Model exported to: {onnx_output_path}")

# Contoh penggunaan:
# export_trained_model_to_onnx('model.pth', 'model.onnx')
'''
    
    return template_code

def tensorflow_to_onnx_template():
    """
    Template untuk mengekspor model TensorFlow ke ONNX
    """
    template_code = '''
# Template untuk export model TensorFlow/Keras ke ONNX
# Install: pip install tf2onnx

import tensorflow as tf
import tf2onnx

def export_tensorflow_to_onnx(tf_model_path, onnx_output_path):
    """
    Export model TensorFlow/Keras ke ONNX
    
    Args:
        tf_model_path: Path ke model TensorFlow (.h5, SavedModel, dll)
        onnx_output_path: Path output file .onnx
    """
    
    # Method 1: Dari SavedModel
    # python -m tf2onnx.convert --saved-model path/to/savedmodel --output model.onnx
    
    # Method 2: Dari .h5 file
    # python -m tf2onnx.convert --keras path/to/model.h5 --output model.onnx
    
    # Method 3: Programmatic
    import tf2onnx
    import onnx
    
    # Load TensorFlow model
    model = tf.keras.models.load_model(tf_model_path)
    
    # Convert to ONNX
    spec = (tf.TensorSpec((None, 48, 48, 1), tf.float32, name="input"),)
    onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
    
    # Save ONNX model
    onnx.save(onnx_model, onnx_output_path)
    
    print(f"✅ TensorFlow model exported to: {onnx_output_path}")

# Contoh penggunaan:
# export_tensorflow_to_onnx('model.h5', 'model.onnx')
'''
    
    return template_code

def main():
    """
    Main function - buat dummy model atau tampilkan template
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='ONNX model utilities for FER2013')
    parser.add_argument('--create-dummy', action='store_true', 
                       help='Create dummy ONNX model for testing')
    parser.add_argument('--output', default='../artifacts/dummy_model.onnx',
                       help='Output path for dummy model')
    parser.add_argument('--show-templates', action='store_true',
                       help='Show export templates for PyTorch/TensorFlow')
    
    args = parser.parse_args()
    
    if args.create_dummy:
        print("🚀 Creating dummy ONNX model for testing...")
        
        # Create output directory
        output_path = pathlib.Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create and export dummy model
        model = create_dummy_model()
        export_to_onnx(model, output_path)
        verify_onnx_model(output_path)
        
        print(f"\n✅ Dummy model created: {output_path}")
        print("🧪 You can now test evaluation with:")
        print(f"python evaluate_fer2013_onnx.py --csv ../data/raw/fer2013.csv --onnx {output_path} --subset 100")
    
    if args.show_templates:
        print("\n" + "="*60)
        print("📝 PYTORCH TO ONNX TEMPLATE")
        print("="*60)
        print(pytorch_to_onnx_template())
        
        print("\n" + "="*60)
        print("📝 TENSORFLOW TO ONNX TEMPLATE")
        print("="*60)
        print(tensorflow_to_onnx_template())
    
    if not args.create_dummy and not args.show_templates:
        parser.print_help()

if __name__ == "__main__":
    main()
