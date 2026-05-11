"""
Create analysis graphs for AI vs Human Text Detection Article
Produces two main visualizations:
1. Class Distribution - Shows imbalance between Human and AI texts
2. Text Length Distribution - Compares character counts between classes
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.patches import Rectangle
import os

# Set style for publication-quality figures
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Set font sizes for better readability in articles
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['figure.dpi'] = 300

# Create output directory for figures
output_dir = 'article_figures'
os.makedirs(output_dir, exist_ok=True)

# Load dataset
print("Loading dataset...")
file_path = r".\kagglehub\datasets\shanegerami\ai-vs-human-text\versions\1\AI_Human.csv"
df = pd.read_csv(file_path)

# Add text length column
df['text_length'] = df['text'].str.len()

print(f"Dataset loaded: {len(df):,} samples")
print(f"Human samples: {len(df[df['generated']==0]):,}")
print(f"AI samples: {len(df[df['generated']==1]):,}")
print(f"\nGenerating figures...")

# ================================================================
# FIGURE 1: CLASS DISTRIBUTION - PIE CHART
# ================================================================

fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Pie chart
colors = ['#3498db', '#e74c3c']
human_count = len(df[df['generated'] == 0])
ai_count = len(df[df['generated'] == 1])

wedges, texts, autotexts = ax1.pie(
    [human_count, ai_count],
    labels=['Human-Written\n(305,797 samples)', 'AI-Generated\n(181,438 samples)'],
    autopct='%1.1f%%',
    colors=colors,
    startangle=90,
    explode=(0.05, 0.05),
    textprops={'fontsize': 12, 'fontweight': 'bold'}
)

# Style the percentage text
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(14)
    autotext.set_fontweight('bold')

ax1.set_title('(a) Class Distribution', fontsize=16, fontweight='bold', pad=20)

# Bar plot
sns.countplot(x='generated', data=df, ax=ax2, palette=colors, hue='generated', legend=False)
ax2.set_title('(b) Sample Count Comparison', fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Text Source', fontsize=14, fontweight='bold')
ax2.set_ylabel('Number of Samples', fontsize=14, fontweight='bold')
ax2.set_xticklabels(['Human (0)', 'AI (1)'], fontsize=12)

# Add value labels on top of bars
for i, v in enumerate([human_count, ai_count]):
    ax2.text(i, v + 5000, f'{v:,}', ha='center', fontsize=12, fontweight='bold')

# Add grid for better readability
ax2.grid(axis='y', alpha=0.3, linestyle='--')

plt.suptitle('AI vs Human Text Dataset Overview', fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()

# Save high-resolution figure
output_path1 = os.path.join(output_dir, 'figure1_class_distribution.png')
plt.savefig(output_path1, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✓ Saved: {output_path1}")

# Optional: Save as PDF for vector graphics (better for publications)
output_path1_pdf = os.path.join(output_dir, 'figure1_class_distribution.pdf')
plt.savefig(output_path1_pdf, bbox_inches='tight', facecolor='white')
print(f"✓ Saved: {output_path1_pdf}")

plt.show()
plt.close()

# ================================================================
# FIGURE 2: TEXT LENGTH DISTRIBUTION
# ================================================================

fig2, axes = plt.subplots(1, 2, figsize=(14, 6))

# Histogram with KDE
ax1 = axes[0]
sns.histplot(data=df, x='text_length', hue='generated', 
             kde=True, bins=100, ax=ax1, alpha=0.6,
             palette=colors, stat='density')
ax1.set_title('(a) Text Length Distribution with KDE', fontsize=14, fontweight='bold')
ax1.set_xlabel('Text Length (characters)', fontsize=12)
ax1.set_ylabel('Density', fontsize=12)
ax1.set_xlim(0, 5000)  # Focus on main distribution
ax1.legend(title='Source', labels=['Human', 'AI'], fontsize=10)
ax1.grid(alpha=0.3, linestyle='--')

# Box plot
ax2 = axes[1]
bp = ax2.boxplot([df[df['generated']==0]['text_length'], 
                  df[df['generated']==1]['text_length']],
                 labels=['Human', 'AI'],
                 patch_artist=True,
                 widths=0.6)

# Customize box colors
bp['boxes'][0].set_facecolor(colors[0])
bp['boxes'][1].set_facecolor(colors[1])
bp['boxes'][0].set_alpha(0.7)
bp['boxes'][1].set_alpha(0.7)

# Customize median lines
bp['medians'][0].set_color('black')
bp['medians'][1].set_color('black')
bp['medians'][0].set_linewidth(2)
bp['medians'][1].set_linewidth(2)

ax2.set_title('(b) Text Length Distribution (Box Plot)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Text Source', fontsize=12)
ax2.set_ylabel('Text Length (characters)', fontsize=12)
ax2.set_ylim(0, 8000)
ax2.grid(axis='y', alpha=0.3, linestyle='--')

# Add statistical annotations
human_mean = df[df['generated']==0]['text_length'].mean()
ai_mean = df[df['generated']==1]['text_length'].mean()
human_median = df[df['generated']==0]['text_length'].median()
ai_median = df[df['generated']==1]['text_length'].median()

# Add text with statistics
stats_text = f"Mean: Human={human_mean:.0f}, AI={ai_mean:.0f}\nMedian: Human={human_median:.0f}, AI={ai_median:.0f}"
ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes, 
         fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.suptitle('Comparative Analysis of Text Lengths', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()

# Save high-resolution figure
output_path2 = os.path.join(output_dir, 'figure2_text_length_analysis.png')
plt.savefig(output_path2, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✓ Saved: {output_path2}")

# Optional: Save as PDF
output_path2_pdf = os.path.join(output_dir, 'figure2_text_length_analysis.pdf')
plt.savefig(output_path2_pdf, bbox_inches='tight', facecolor='white')
print(f"✓ Saved: {output_path2_pdf}")

plt.show()
plt.close()

# ================================================================
# PRINT STATISTICS FOR THE ARTICLE
# ================================================================

print("\n" + "="*60)
print("STATISTICS FOR YOUR ARTICLE")
print("="*60)

print(f"\n📊 DATASET OVERVIEW:")
print(f"   • Total samples: {len(df):,}")
print(f"   • Human-written: {human_count:,} ({human_count/len(df)*100:.1f}%)")
print(f"   • AI-generated: {ai_count:,} ({ai_count/len(df)*100:.1f}%)")
print(f"   • Imbalance ratio: {human_count/ai_count:.2f}:1 (Human:AI)")

print(f"\n📏 TEXT LENGTH STATISTICS:")
print(f"   Human texts:")
print(f"      • Mean length: {human_mean:.0f} characters")
print(f"      • Median length: {human_median:.0f} characters")
print(f"      • Std deviation: {df[df['generated']==0]['text_length'].std():.0f}")
print(f"   AI texts:")
print(f"      • Mean length: {ai_mean:.0f} characters")
print(f"      • Median length: {ai_median:.0f} characters")
print(f"      • Std deviation: {df[df['generated']==1]['text_length'].std():.0f}")

print(f"\n📈 KEY INSIGHTS FOR ARTICLE:")
print(f"   1. Dataset shows class imbalance with {human_count/ai_count:.2f}× more human samples")
print(f"   2. Human texts are on average {human_mean - ai_mean:.0f} characters longer than AI texts")
print(f"   3. Both distributions show similar patterns but with different central tendencies")

print(f"\n✅ Figures saved to: {os.path.abspath(output_dir)}/")
print(f"   - figure1_class_distribution.png (and .pdf)")
print(f"   - figure2_text_length_analysis.png (and .pdf)")

# ================================================================
# BONUS: Create a combined figure for the article
# ================================================================

fig3, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

# Class distribution pie
ax1.pie([human_count, ai_count], labels=['Human', 'AI'], autopct='%1.1f%%',
        colors=colors, startangle=90)
ax1.set_title('Class Distribution', fontsize=14, fontweight='bold')

# Class distribution bar
sns.countplot(x='generated', data=df, ax=ax2, palette=colors, hue='generated', legend=False)
ax2.set_title('Sample Count', fontsize=14, fontweight='bold')
ax2.set_xlabel('Source')
ax2.set_ylabel('Count')
ax2.set_xticklabels(['Human', 'AI'])
for i, v in enumerate([human_count, ai_count]):
    ax2.text(i, v + 5000, f'{v:,}', ha='center')

# Length distribution histogram
sns.histplot(data=df, x='text_length', hue='generated', kde=True, bins=100, ax=ax3, alpha=0.6)
ax3.set_title('Text Length Distribution', fontsize=14, fontweight='bold')
ax3.set_xlabel('Characters')
ax3.set_xlim(0, 5000)

# Length comparison boxplot
ax4.boxplot([df[df['generated']==0]['text_length'], df[df['generated']==1]['text_length']],
            labels=['Human', 'AI'], patch_artist=True)
ax4.set_title('Length Comparison', fontsize=14, fontweight='bold')
ax4.set_ylabel('Characters')
ax4.set_ylim(0, 8000)

plt.suptitle('AI vs Human Text Analysis - Key Findings', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()

# Save combined figure
output_path3 = os.path.join(output_dir, 'figure_combined_analysis.png')
plt.savefig(output_path3, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✓ Saved combined figure: {output_path3}")

plt.show()
plt.close()

print("\n🎉 All figures created successfully!")