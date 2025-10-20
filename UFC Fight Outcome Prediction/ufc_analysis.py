import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# Set UFC-themed style
plt.style.use('dark_background')
plt.rcParams.update({
    'figure.figsize': (12, 6),
    'font.family': 'Roboto',
    'font.weight': 'bold',
    'axes.facecolor': '#111111',
    'figure.facecolor': '#000000',
    'grid.color': '#ff0000',
    'text.color': 'white',
    'axes.labelcolor': 'white',
    'axes.edgecolor': '#ff0000',
    'xtick.color': 'white',
    'ytick.color': 'white',
    'axes.grid': True,
    'grid.alpha': 0.1,
    'axes.titleweight': 'bold',
    'axes.titlesize': 14,
    'axes.titlecolor': 'white'
})

# ============================================
# 1. LOAD AND EXPLORE DATA
# ============================================
print("="*60)
print("UFC FIGHT PREDICTION PROJECT")
print("="*60)

# Load datasets
df = pd.read_csv('ufc-master.csv')
upcoming = pd.read_csv('upcoming.csv')

print(f"\n✓ Loaded {len(df)} historical fights")
print(f"✓ Loaded {len(upcoming)} upcoming fights")
print(f"✓ Dataset shape: {df.shape}")

# ============================================
# 2. STATISTICAL ANALYSIS
# ============================================
print("\n" + "="*60)
print("STATISTICAL ANALYSIS")
print("="*60)

# Basic statistics
print("\n--- Dataset Overview ---")
print(f"Total Fights: {len(df)}")
print(f"Date Range: {df['Date'].min()} to {df['Date'].max()}")
print(f"Missing Values: {df.isnull().sum().sum()}")

# Win rates
red_wins = (df['Winner'] == 'Red').sum()
blue_wins = (df['Winner'] == 'Blue').sum()
print(f"\nRed Corner Wins: {red_wins} ({red_wins/len(df)*100:.1f}%)")
print(f"Blue Corner Wins: {blue_wins} ({blue_wins/len(df)*100:.1f}%)")

# Finish types
finish_counts = df['Finish'].value_counts()
print(f"\n--- Fight Outcomes ---")
for finish_type, count in finish_counts.items():
    print(f"{finish_type}: {count} ({count/len(df)*100:.1f}%)")

# Descriptive statistics for key features
print("\n--- Red Fighter Statistics ---")
red_stats = df[['RedAvgSigStrLanded', 'RedAvgTDPct', 'RedCurrentWinStreak', 
                'RedHeightCms', 'RedReachCms', 'RedAge']].describe()
print(red_stats)

print("\n--- Blue Fighter Statistics ---")
blue_stats = df[['BlueAvgSigStrLanded', 'BlueAvgTDPct', 'BlueCurrentWinStreak',
                 'BlueHeightCms', 'BlueReachCms', 'BlueAge']].describe()
print(blue_stats)

# ============================================
# 3. DATA VISUALIZATION
# ============================================
print("\n" + "="*60)
print("GENERATING VISUALIZATIONS")
print("="*60)

# Figure 1: Betting Odds Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Red Corner Plot
axes[0].hist(df['RedOdds'].dropna(), bins=50, color='#ff0000', alpha=0.7, edgecolor='#ffffff')
axes[0].set_title('Red Fighter Odds Distribution', pad=20)
axes[0].set_xlabel('Betting Odds', labelpad=10)
axes[0].set_ylabel('Frequency', labelpad=10)
axes[0].axvline(df['RedOdds'].mean(), color='#ff3333', linestyle='--', linewidth=2, label='Mean')
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)
axes[0].legend(facecolor='#111111', edgecolor='#ff0000', labelcolor='white')

# Blue Corner Plot
axes[1].hist(df['BlueOdds'].dropna(), bins=50, color='#0066cc', alpha=0.7, edgecolor='#ffffff')
axes[1].set_title('Blue Fighter Odds Distribution', pad=20)
axes[1].set_xlabel('Betting Odds', labelpad=10)
axes[1].set_ylabel('Frequency', labelpad=10)
axes[1].axvline(df['BlueOdds'].mean(), color='#3399ff', linestyle='--', linewidth=2, label='Mean')
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
axes[1].legend(facecolor='#111111', edgecolor='#0066cc', labelcolor='white')

plt.tight_layout()
# Save with transparent background
plt.savefig('images/1_odds_distribution.png', dpi=300, bbox_inches='tight', 
            facecolor='#111111', edgecolor='none')
print("✓ Saved: 1_odds_distribution.png")

# Figure 2: Win Rate by Weight Class
plt.figure(figsize=(12, 6))
weight_class_wins = df.groupby('WeightClass').apply(
    lambda x: (x['Winner'] == 'Red').sum() / len(x) * 100
).sort_values(ascending=False)

# Create gradient colors from red to dark red
colors = ['#ff0000' if x > 50 else '#990000' for x in weight_class_wins.values]
bars = weight_class_wins.plot(kind='bar', color=colors, edgecolor='#ffffff', width=0.8)

plt.title('Red Corner Win Rate by Weight Class', pad=20)
plt.xlabel('Weight Class', labelpad=10)
plt.ylabel('Win Rate (%)', labelpad=10)
plt.xticks(rotation=45, ha='right')
plt.axhline(50, color='#ff3333', linestyle='--', linewidth=1, alpha=0.5)

# Remove top and right spines
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('images/2_weightclass_winrate.png', dpi=300, bbox_inches='tight',
            facecolor='#111111', edgecolor='none')
print("✓ Saved: 2_weightclass_winrate.png")

# Figure 3: Correlation Matrix
correlation_features = ['WinStreakDif', 'SigStrDif', 'AvgTDDif', 'HeightDif', 
                        'ReachDif', 'AgeDif', 'WinDif', 'LossDif']
df['Winner_Binary'] = (df['Winner'] == 'Red').astype(int)
corr_data = df[correlation_features + ['Winner_Binary']].corr()['Winner_Binary'].drop('Winner_Binary')

plt.figure(figsize=(10, 6))
colors_corr = ['#ff0000' if x < 0 else '#00ff00' for x in corr_data.values]
bars = plt.barh(corr_data.index, corr_data.values, color=colors_corr, edgecolor='#ffffff', alpha=0.7)

# Add value labels on the bars
for i, v in enumerate(corr_data.values):
    plt.text(v + (0.01 if v >= 0 else -0.01), 
             i,
             f'{v:.2f}',
             va='center',
             ha='left' if v >= 0 else 'right',
             color='white')

plt.title('Feature Correlation with Red Fighter Winning', pad=20)
plt.xlabel('Correlation Coefficient', labelpad=10)
plt.axvline(0, color='#ff3333', linewidth=1, linestyle='--')

# Remove top and right spines
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('images/3_correlation_analysis.png', dpi=300, bbox_inches='tight',
            facecolor='#111111', edgecolor='none')
print("✓ Saved: 3_correlation_analysis.png")

# Figure 4: Fighter Stats Comparison
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
plt.subplots_adjust(hspace=0.3, wspace=0.3)

stats_to_plot = [
    ('RedAvgSigStrLanded', 'BlueAvgSigStrLanded', 'Avg Significant Strikes Landed'),
    ('RedAvgTDPct', 'BlueAvgTDPct', 'Avg Takedown Accuracy (%)'),
    ('RedCurrentWinStreak', 'BlueCurrentWinStreak', 'Current Win Streak'),
    ('RedHeightCms', 'BlueHeightCms', 'Height (cm)'),
    ('RedReachCms', 'BlueReachCms', 'Reach (cm)'),
    ('RedAge', 'BlueAge', 'Age')
]

for idx, (red_col, blue_col, title) in enumerate(stats_to_plot):
    ax = axes[idx // 3, idx % 3]
    data_to_plot = [df[red_col].dropna(), df[blue_col].dropna()]
    
    # Create UFC-themed boxplot
    bp = ax.boxplot(data_to_plot, labels=['Red', 'Blue'], patch_artist=True,
                    boxprops=dict(facecolor='#111111', color='#ffffff', alpha=0.7),
                    whiskerprops=dict(color='#ffffff'),
                    capprops=dict(color='#ffffff'),
                    flierprops=dict(color='#ff0000', markeredgecolor='#ffffff'),
                    medianprops=dict(color='#ff0000', linewidth=2))
    
    # Set colors for each box
    bp['boxes'][0].set_facecolor('#ff0000')
    bp['boxes'][1].set_facecolor('#0066cc')
    
    # Customize plot
    ax.set_title(title, pad=10)
    ax.grid(True, alpha=0.1, color='#ff0000')
    
    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Set label colors
    ax.tick_params(colors='white')
    
    # Add subtle red box around the plot
    for spine in ax.spines.values():
        spine.set_edgecolor('#ff0000')
        spine.set_alpha(0.3)

plt.tight_layout()
plt.savefig('images/4_fighter_stats_comparison.png', dpi=300, bbox_inches='tight',
            facecolor='#111111', edgecolor='none')
print("✓ Saved: 4_fighter_stats_comparison.png")

# ============================================
# 4. DATA PREPROCESSING
# ============================================
print("\n" + "="*60)
print("DATA PREPROCESSING")
print("="*60)

# Select features
feature_columns = [
    'WinStreakDif', 'SigStrDif', 'AvgTDDif', 'AvgSubAttDif',
    'HeightDif', 'ReachDif', 'AgeDif', 'WinDif', 'LossDif',
    'TotalRoundDif', 'KODif', 'SubDif', 'LongestWinStreakDif',
    'RedOdds', 'BlueOdds', 'RedCurrentWinStreak', 'BlueCurrentWinStreak',
    'RedAvgSigStrLanded', 'BlueAvgSigStrLanded', 'RedAvgTDPct', 'BlueAvgTDPct',
    'RedWins', 'BlueWins', 'RedLosses', 'BlueLosses', 'TitleBout'
]

# Prepare data
df_clean = df[feature_columns + ['Winner']].copy()
df_clean = df_clean.dropna()

# Convert TitleBout to binary
df_clean['TitleBout'] = df_clean['TitleBout'].astype(int)

# Prepare X and y
X = df_clean[feature_columns]
y = (df_clean['Winner'] == 'Red').astype(int)

print(f"✓ Features selected: {len(feature_columns)}")
print(f"✓ Clean dataset size: {len(df_clean)}")
print(f"✓ Feature matrix shape: {X.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training set: {len(X_train)} samples")
print(f"✓ Test set: {len(X_test)} samples")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✓ Features standardized")

# ============================================
# 5. MODEL TRAINING
# ============================================
print("\n" + "="*60)
print("MODEL TRAINING: RANDOM FOREST CLASSIFIER")
print("="*60)

print("\n--- Why Random Forest? ---")
print("✓ Handles non-linear relationships between features")
print("✓ Robust to outliers and missing data")
print("✓ Provides feature importance rankings")
print("✓ Reduces overfitting through ensemble learning")
print("✓ Works well with mixed data types")
print("✓ Suitable for binary classification problems")

# Train model
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)

print("\n--- Hyperparameters ---")
print(f"Number of trees: 200")
print(f"Max depth: 15")
print(f"Min samples split: 10")
print(f"Min samples leaf: 5")

print("\nTraining model...")
rf_model.fit(X_train_scaled, y_train)
print("✓ Model training complete!")

# ============================================
# 6. MODEL EVALUATION
# ============================================
print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

# Predictions
y_pred = rf_model.predict(X_test_scaled)
y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print("\n--- Performance Metrics ---")
print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"F1 Score:  {f1:.4f} ({f1*100:.2f}%)")
print(f"ROC-AUC:   {roc_auc:.4f} ({roc_auc*100:.2f}%)")

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, 
                          target_names=['Blue Wins', 'Red Wins']))

# ============================================
# 7. VISUALIZATION - CONFUSION MATRIX
# ============================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn', cbar=True,
            xticklabels=['Blue Wins', 'Red Wins'],
            yticklabels=['Blue Wins', 'Red Wins'],
            annot_kws={'size': 16, 'weight': 'bold'})
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.tight_layout()
plt.savefig('5_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: 5_confusion_matrix.png")

# ============================================
# 8. VISUALIZATION - ROC CURVE
# ============================================
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='red', lw=3, label=f'ROC Curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve - Random Forest Classifier', fontsize=16, fontweight='bold')
plt.legend(loc='lower right', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('6_roc_curve.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 6_roc_curve.png")

# ============================================
# 9. FEATURE IMPORTANCE
# ============================================
feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n--- Top 10 Most Important Features ---")
print(feature_importance.head(10).to_string(index=False))

plt.figure(figsize=(12, 8))
top_features = feature_importance.head(15)
colors_imp = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top_features)))
plt.barh(top_features['Feature'], top_features['Importance'], color=colors_imp, edgecolor='black')
plt.xlabel('Importance Score', fontsize=12)
plt.title('Top 15 Feature Importance - Random Forest', fontsize=16, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('7_feature_importance.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: 7_feature_importance.png")

# ============================================
# 10. PREDICTIONS ON UPCOMING FIGHTS
# ============================================
print("\n" + "="*60)
print("PREDICTIONS FOR UPCOMING FIGHTS")
print("="*60)

if len(upcoming) > 0:
    upcoming_clean = upcoming[feature_columns].copy()
    upcoming_clean['TitleBout'] = upcoming_clean['TitleBout'].astype(int)
    upcoming_clean = upcoming_clean.fillna(0)
    
    upcoming_scaled = scaler.transform(upcoming_clean)
    predictions = rf_model.predict(upcoming_scaled)
    probabilities = rf_model.predict_proba(upcoming_scaled)
    
    print(f"\n✓ Generated predictions for {len(upcoming)} upcoming fights\n")
    
    for idx in range(len(upcoming)):
        red = upcoming.iloc[idx]['RedFighter']
        blue = upcoming.iloc[idx]['BlueFighter']
        pred_winner = 'Red' if predictions[idx] == 1 else 'Blue'
        prob_red = probabilities[idx][1] * 100
        prob_blue = probabilities[idx][0] * 100
        
        print(f"Fight {idx + 1}: {red} vs {blue}")
        print(f"  Prediction: {pred_winner} Corner")
        print(f"  Red Win Probability: {prob_red:.1f}%")
        print(f"  Blue Win Probability: {prob_blue:.1f}%")
        print(f"  Red Odds: {upcoming.iloc[idx]['RedOdds']}")
        print(f"  Blue Odds: {upcoming.iloc[idx]['BlueOdds']}")
        print("-" * 50)

# ============================================
# 11. SUMMARY
# ============================================
print("\n" + "="*60)
print("PROJECT SUMMARY")
print("="*60)
print("\n✓ Statistical analysis completed")
print("✓ 7 visualizations generated")
print("✓ Random Forest model trained and evaluated")
print("✓ Model achieves {:.1f}% accuracy on test set".format(accuracy * 100))
print("✓ Predictions generated for upcoming fights")
print("\nAll visualizations saved as PNG files in the current directory!")
print("="*60)