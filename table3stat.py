import pandas as pd

df = pd.read_csv(r'C:\Users\fzkar\OneDrive\Desktop\Fawzia_Zehra-Work\WOAH\full_results_MERGED.csv')

# Error counts per model
print("Error rows per model:")
print(df[df['error'] == True].groupby('model').size())
print('Total error rows:', df['error'].sum())

# After removing errors and HateXplain
clean = df[(df['error'] == False) & (df['dataset'] != 'HateXplain')].copy()

# Remove refusal rows
refusals = ["I'm sorry", "I cannot", "I can't assist",
            "I'm unable", "I apologize"]
mask = clean['C2_translation'].str.contains('|'.join(refusals), na=False)
print(f"\nRefusal rows removed: {mask.sum()}")
clean = clean[~mask]

print("\nRows per model after removing errors, HateXplain, and refusals:")
print(clean.groupby('model').size())
print('Total clean rows:', len(clean))

# ── NEW: Cleaned instances per dataset ───────────────────────────────────────
print("\nCleaned instances per dataset (all models combined):")
print(clean.groupby('dataset').size())

print("\nCleaned instances per dataset per model:")
print(clean.groupby(['dataset', 'model']).size().unstack(fill_value=0))

print("\nCleaned instances per dataset (unique texts, model-agnostic):")
print(clean.groupby('dataset')['text_original'].nunique())

# Instability per model
print("\nInstability per model (%):")
print((clean.groupby('model')['instability'].mean() * 100).round(1))

# Instability per dataset per model
print("\nInstability per dataset per model (%):")
print((clean.groupby(['dataset', 'model'])['instability']
       .mean() * 100).round(1).unstack())

# Missed-in-Urdu per model
print("\nMissed-in-Urdu per model (%):")
print((clean.groupby('model')['missed_in_urdu'].mean() * 100).round(1))

# Mean across all models
instab = clean.groupby('model')['instability'].mean() * 100
missed = clean.groupby('model')['missed_in_urdu'].mean() * 100
print(f"\nMean instability: {instab.mean().round(1)}%")
print(f"Mean missed-in-Urdu: {missed.mean().round(1)}%")