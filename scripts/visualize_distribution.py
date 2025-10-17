import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import pathlib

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

def create_distribution_plots():
    """Membuat visualisasi distribusi kelas"""
    
    # Baca data distribusi kelas
    df = pd.read_csv("../artifacts/class_distribution.csv")
    
    # Tambahkan nama emosi
    df['emotion'] = df['class'].map(EMOTION_NAMES)
    
    # Buat figure dengan subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('FER2013 Dataset - Class Distribution Analysis', fontsize=16, fontweight='bold')
    
    # 1. Bar chart distribusi per split
    splits = ['train', 'val', 'test']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i, split in enumerate(splits):
        split_data = df[df['split'] == split]
        ax1.bar([x + i*0.25 for x in range(len(split_data))], 
               split_data['count'], 
               width=0.25, 
               label=split.title(),
               color=colors[i],
               alpha=0.8)
    
    ax1.set_xlabel('Emotion Classes')
    ax1.set_ylabel('Count')
    ax1.set_title('Sample Count by Split')
    ax1.set_xticks([x + 0.25 for x in range(7)])
    ax1.set_xticklabels([EMOTION_NAMES[i] for i in range(7)], rotation=45)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. Pie chart untuk training set
    train_data = df[df['split'] == 'train']
    colors_pie = plt.cm.Set3(np.linspace(0, 1, len(train_data)))
    
    wedges, texts, autotexts = ax2.pie(train_data['count'], 
                                      labels=[EMOTION_NAMES[cls] for cls in train_data['class']], 
                                      autopct='%1.1f%%',
                                      colors=colors_pie,
                                      startangle=90)
    ax2.set_title('Training Set Distribution')
    
    # 3. Percentage comparison across splits
    pivot_data = df.pivot(index='class', columns='split', values='percent')
    
    x = np.arange(len(pivot_data))
    width = 0.25
    
    for i, split in enumerate(['train', 'val', 'test']):
        ax3.bar(x + i*width, pivot_data[split], width, 
               label=split.title(), color=colors[i], alpha=0.8)
    
    ax3.set_xlabel('Emotion Classes')
    ax3.set_ylabel('Percentage (%)')
    ax3.set_title('Percentage Distribution Across Splits')
    ax3.set_xticks(x + width)
    ax3.set_xticklabels([EMOTION_NAMES[i] for i in range(7)], rotation=45)
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. Class weights visualization
    weights_df = pd.read_csv("../artifacts/class_weights.csv")
    weights_df['emotion'] = weights_df['class'].map(EMOTION_NAMES)
    weights_df = weights_df.sort_values('weight', ascending=False)
    
    bars = ax4.bar(range(len(weights_df)), weights_df['weight'], 
                   color=plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(weights_df))))
    
    ax4.set_xlabel('Emotion Classes')
    ax4.set_ylabel('Class Weight')
    ax4.set_title('Class Weights for Imbalanced Dataset')
    ax4.set_xticks(range(len(weights_df)))
    ax4.set_xticklabels(weights_df['emotion'], rotation=45)
    ax4.grid(axis='y', alpha=0.3)
    
    # Tambahkan nilai di atas bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # Simpan grafik
    output_dir = pathlib.Path("../artifacts/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_dir / "class_distribution_analysis.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "class_distribution_analysis.pdf", bbox_inches='tight')
    
    print(f"✅ Grafik disimpan di: {output_dir}")
    print("📊 Files created:")
    print("  - class_distribution_analysis.png")
    print("  - class_distribution_analysis.pdf")
    
    # Tampilkan grafik
    plt.show()

def print_summary():
    """Print ringkasan statistik"""
    df = pd.read_csv("../artifacts/class_distribution.csv")
    train_data = df[df['split'] == 'train']
    
    print("\n" + "="*60)
    print("📊 RINGKASAN DISTRIBUSI KELAS FER2013")
    print("="*60)
    
    print("\n🎯 TRAINING SET DISTRIBUTION:")
    for _, row in train_data.iterrows():
        emotion = EMOTION_NAMES[row['class']]
        print(f"  {emotion:>10}: {row['count']:>6,} samples ({row['percent']:>5.1f}%)")
    
    print(f"\n📈 Total Training Samples: {train_data['count'].sum():,}")
    
    # Identifikasi kelas minority dan majority
    min_class = train_data.loc[train_data['percent'].idxmin()]
    max_class = train_data.loc[train_data['percent'].idxmax()]
    
    print(f"\n⚠️  IMBALANCE ANALYSIS:")
    print(f"  Minority class: {EMOTION_NAMES[min_class['class']]} ({min_class['percent']:.1f}%)")
    print(f"  Majority class: {EMOTION_NAMES[max_class['class']]} ({max_class['percent']:.1f}%)")
    print(f"  Imbalance ratio: {max_class['percent']/min_class['percent']:.1f}:1")
    
    print("\n💡 Class weights akan membantu mengatasi ketidakseimbangan ini!")

if __name__ == "__main__":
    print("🎨 Generating FER2013 Distribution Visualizations...")
    
    try:
        create_distribution_plots()
        print_summary()
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Pastikan file artifacts/class_distribution.csv dan class_weights.csv ada!")
