#!/usr/bin/env python3
"""
Script untuk membuat dummy FER2013 dataset untuk testing evaluation pipeline
"""

import pandas as pd
import numpy as np
import os

def create_dummy_fer2013_csv(output_path: str, num_samples: int = 1000):
    """Buat dummy FER2013 CSV untuk testing"""
    
    # FER2013 emotion labels
    emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    
    # Generate random data
    data = []
    for i in range(num_samples):
        # Random emotion label (0-6)
        emotion = np.random.randint(0, 7)
        
        # Random pixel values (48x48 = 2304 pixels), normalized 0-255
        pixels = np.random.randint(0, 256, size=(48*48))
        pixel_str = ' '.join(map(str, pixels))
        
        # Random usage split (Training/PrivateTest/PublicTest)
        usage = np.random.choice(['Training', 'PrivateTest', 'PublicTest'], 
                                p=[0.8, 0.1, 0.1])
        
        data.append({
            'emotion': emotion,
            'pixels': pixel_str,
            'Usage': usage
        })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Create directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f"✅ Dummy FER2013 dataset dibuat: {output_path}")
    print(f"   Total samples: {len(df)}")
    print(f"   Columns: {list(df.columns)}")
    print(f"   Usage distribution:")
    print(df['Usage'].value_counts().to_string())
    print(f"   Emotion distribution:")
    print(df['emotion'].value_counts().sort_index().to_string())
    print(f"   Sample pixel range: [{df.iloc[0]['pixels'].split()[0]}, {df.iloc[0]['pixels'].split()[-1]}]")

if __name__ == "__main__":
    # Path output
    output_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "fer2013.csv")
    
    print("🔧 Membuat dummy FER2013 dataset untuk testing...")
    create_dummy_fer2013_csv(output_path, num_samples=1000)
    
    print(f"\n🎯 Dataset siap untuk testing evaluasi ONNX model!")
