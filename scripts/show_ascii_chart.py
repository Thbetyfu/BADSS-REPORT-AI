import pandas as pd
import pathlib

def create_ascii_chart():
    """Membuat chart ASCII sederhana untuk terminal"""
    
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
    
    # Baca data
    df = pd.read_csv("../artifacts/class_distribution.csv")
    train_data = df[df['split'] == 'train'].sort_values('count', ascending=False)
    
    print("\n" + "="*80)
    print(" 📊 FER2013 TRAINING SET DISTRIBUTION (Visual Chart)")
    print("="*80)
    
    max_count = train_data['count'].max()
    max_bar_length = 50
    
    print(f"\n{'Emotion':<12} {'Count':<8} {'%':<6} {'Distribution'}")
    print("-" * 80)
    
    for _, row in train_data.iterrows():
        emotion = EMOTION_NAMES[row['class']]
        count = int(row['count'])
        percent = row['percent']
        
        # Hitung panjang bar
        bar_length = int((count / max_count) * max_bar_length)
        bar = "█" * bar_length + "░" * (max_bar_length - bar_length)
        
        print(f"{emotion:<12} {count:<8,} {percent:<5.1f}% |{bar}|")
    
    print("-" * 80)
    print(f"{'Total':<12} {train_data['count'].sum():<8,} {train_data['percent'].sum():<5.1f}%")
    
    # Class weights visualization
    weights_df = pd.read_csv("../artifacts/class_weights.csv")
    weights_dict = dict(zip(weights_df['class'], weights_df['weight']))
    
    print("\n" + "="*80)
    print(" ⚖️  CLASS WEIGHTS FOR BALANCING")
    print("="*80)
    
    max_weight = max(weights_dict.values())
    
    print(f"\n{'Emotion':<12} {'Weight':<8} {'Relative Weight'}")
    print("-" * 80)
    
    for class_id in sorted(weights_dict.keys()):
        emotion = EMOTION_NAMES[class_id]
        weight = weights_dict[class_id]
        
        # Buat bar untuk weight
        bar_length = int((weight / max_weight) * 40)
        bar = "▓" * bar_length
        
        print(f"{emotion:<12} {weight:<7.2f} |{bar}")
    
    print("\n💡 Kelas dengan weight tinggi = kelas minoritas yang perlu lebih diperhatikan")
    print("💡 Disgust memiliki weight tertinggi (9.36) karena hanya 1.5% dari dataset")

if __name__ == "__main__":
    create_ascii_chart()
