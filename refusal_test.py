import pandas as pd

df = pd.read_csv(r'C:\Users\fzkar\OneDrive\Desktop\Fawzia_Zehra-Work\WOAH\full_results_MERGED.csv')
clean = df[(df['error'] == False) & (df['dataset'] != 'HateXplain')].copy()

refusals = ["I'm sorry", "I cannot", "I can't assist", 
            "I'm unable", "I apologize"]
mask = clean['C2_translation'].str.contains('|'.join(refusals), na=False)

print(f"Total clean rows: {len(clean)}")
print(f"Refusal rows: {mask.sum()}")
print(f"Refusal rows by model:")
print(clean[mask].groupby('model').size())
print(f"\nRefusal rows by dataset:")
print(clean[mask].groupby('dataset').size())