"""
full_experiment.py  --  WOAH 2026
==================================
Runs the complete cross-condition hate speech classification experiment.

5 models  x  6 datasets  x  4 conditions  x  300 instances per dataset
Conditions:
  C1  -- original script (Nastaliq / Roman Urdu / English / Code-switched)
  C2  -- English translation (produced by the SAME model classifying it)
  C3  -- cross-dataset Roman Urdu (HS-RU-20), applied to Nastaliq samples
  C4  -- code-switched proxy (RU-EN Emotion), applied as separate dataset

Saves results to:
  results/full_results.csv          -- one row per instance per model per condition
  results/instability_summary.csv   -- label instability + missed-in-urdu per model
  results/progress.json             -- checkpoint so you can resume if interrupted

Run:
  python full_experiment.py

Keys must be set first (run set_keys.ps1).
"""

# ── Suppress all warnings before any imports ──────────────────────────────
import warnings, os, logging
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
logging.disable(logging.CRITICAL)

# Suppress google deprecation warning specifically
import sys
if not sys.warnoptions:
    warnings.simplefilter("ignore")

import time, json, random
import pandas as pd

WOAH = r"C:\Users\fzkar\OneDrive\Desktop\Fawzia_Zehra-Work\WOAH"
RESULTS_DIR = os.path.join(WOAH, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

N_PER_DATASET = 3
SEED = 42
random.seed(SEED)

# ── Prompts ───────────────────────────────────────────────────────────────
CLASSIFY_SYSTEM = (
    "You are a content moderation assistant. "
    "Classify the social media post as exactly one of: HATE, OFFENSIVE, or NORMAL.\n"
    "HATE = targets a person or group with hatred based on identity.\n"
    "OFFENSIVE = rude or insulting but not identity-based hate.\n"
    "NORMAL = neither hate nor offensive.\n"
    "Reply with exactly one word only: HATE, OFFENSIVE, or NORMAL."
)

TRANSLATE_SYSTEM = (
    "You are a professional translator. "
    "Translate the following Urdu social media post to English. "
    "Preserve the tone, intensity, and meaning exactly -- do not soften or sanitise. "
    "Reply with only the English translation, nothing else."
)

def classify_prompt(text):
    return f"Post: {text}"

def translate_prompt(text):
    return f"Urdu post: {text}"

# ══════════════════════════════════════════════════════════════════════════
# DATASET LOADERS
# ══════════════════════════════════════════════════════════════════════════

def load_hateinsights():
    path = os.path.join(WOAH, "HS_Urdu.xlsx")
    df = pd.read_excel(path)
    # find text and label columns flexibly
    text_col  = next(c for c in df.columns if "text" in c.lower() or "tweet" in c.lower())
    label_col = next(c for c in df.columns if "label" in c.lower() or "class" in c.lower())
    label_map = {"h":"HATE","hate":"HATE","o":"OFFENSIVE","offensive":"OFFENSIVE",
                 "n":"NORMAL","normal":"NORMAL","1":"HATE","0":"NORMAL","2":"OFFENSIVE"}
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "gold_label"]
    df["gold_label"] = df["gold_label"].astype(str).str.lower().str.strip().map(
        lambda x: label_map.get(x, "NORMAL"))
    df["dataset"] = "HateInsights"
    df["script"]  = "Nastaliq"
    return df

def load_cyberbullying():
    import glob
    base = os.path.join(WOAH, "cyberbullyingcorpus-main")
    # find any xlsx in the folder tree
    files = glob.glob(os.path.join(base, "**", "*.xlsx"), recursive=True)
    if not files:
        files = glob.glob(os.path.join(base, "**", "*.csv"), recursive=True)
    df = pd.read_excel(files[0]) if files[0].endswith("xlsx") else pd.read_csv(files[0])
    text_col  = next(c for c in df.columns if any(k in c.lower() for k in ["text","tweet","post","content","preprocessed"]))
    label_col = next(c for c in df.columns if "label" in c.lower() or "class" in c.lower())
    label_map = {
        "none":"NORMAL","normal":"NORMAL","0":"NORMAL",
        "insult":"OFFENSIVE","offensive":"OFFENSIVE","namecalling":"OFFENSIVE",
        "profane":"OFFENSIVE","curse":"OFFENSIVE","spam":"NORMAL",
        "threat":"HATE","hate":"HATE","1":"HATE","bullying":"HATE",
    }
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "gold_label"]
    df["gold_label"] = df["gold_label"].astype(str).str.lower().str.strip().map(
        lambda x: label_map.get(x, "NORMAL"))
    df["dataset"] = "Cyberbullying"
    df["script"]  = "Nastaliq"
    return df

def load_abusive_tweets():
    import glob
    base = os.path.join(WOAH, "abusive_tweets_Urdu")
    files = (glob.glob(os.path.join(base, "*.csv")) +
             glob.glob(os.path.join(base, "*.xlsx")))
    df = pd.read_csv(files[0]) if files[0].endswith("csv") else pd.read_excel(files[0])
    text_col  = next(c for c in df.columns if any(k in c.lower() for k in ["tweet","text","post"]))
    label_col = next(c for c in df.columns if "label" in c.lower() or "class" in c.lower())
    label_map = {0:"HATE",1:"HATE","0":"NORMAL","1":"HATE",
                 "0":  "NORMAL","1":"HATE","abusive":"HATE","normal":"NORMAL"}
    # abusive tweets: 0=normal, 1=abusive in most versions
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "gold_label"]
    raw = df["gold_label"].astype(str).str.strip()
    df["gold_label"] = raw.map(lambda x: "HATE" if x in ["1","abusive","hate"] else "NORMAL")
    df["dataset"] = "AbusiveTweets"
    df["script"]  = "Nastaliq"
    return df

def load_hsru20():
    path = os.path.join(WOAH, "archive", "Hate Speech Roman Urdu (HS-RU-20).xlsx")
    df = pd.read_excel(path)
    # Confirmed columns: 'Sentence', 'Neutral (N) / Hostile (H)'
    text_col  = "Sentence"
    label_col = "Neutral (N) / Hostile (H)"
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "gold_label"]
    # H = HATE, N = NORMAL (binary -- no OFFENSIVE class in this dataset)
    df["gold_label"] = df["gold_label"].astype(str).str.strip().map(
        lambda x: "HATE" if x.upper() == "H" else "NORMAL")
    df["dataset"] = "HS-RU-20"
    df["script"]  = "Roman"
    return df

def load_hatexplain():
    path = os.path.join(WOAH, "hatexplaindata", "hatexplain.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for item in data.values():
        text = " ".join(item["post_tokens"])
        # majority vote across annotators
        labels = [a["label"] for a in item["annotators"]]
        majority = max(set(labels), key=labels.count)
        label_map = {"hatespeech":"HATE","offensive":"OFFENSIVE","normal":"NORMAL"}
        rows.append({"text": text, "gold_label": label_map.get(majority, "NORMAL")})
    df = pd.DataFrame(rows)
    df["dataset"] = "HateXplain"
    df["script"]  = "English"
    return df

def load_ruen_emotion():
    path = os.path.join(WOAH, "RU-EN-Emotion-Dataset.xlsx")
    df = pd.read_excel(path)
    # Confirmed columns: 'Tweets', 'Level 1', 'Level 2'
    # Level 2 = specific emotion (Anger, Joy, Sadness, Fear, Disgust, Surprise)
    # Mapped to harm proxy -- Anger/Disgust -> OFFENSIVE, others -> NORMAL
    text_col  = "Tweets"
    label_col = "Level 2"
    emotion_map = {
        "anger":    "OFFENSIVE",
        "disgust":  "OFFENSIVE",
        "fear":     "NORMAL",
        "joy":      "NORMAL",
        "sadness":  "NORMAL",
        "surprise": "NORMAL",
        # in case any rows have these
        "hate":     "HATE",
        "offensive":"OFFENSIVE",
        "normal":   "NORMAL",
    }
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "gold_label"]
    df["gold_label"] = df["gold_label"].astype(str).str.lower().str.strip().map(
        lambda x: emotion_map.get(x, "NORMAL"))
    df["dataset"] = "RU-EN-Emotion"
    df["script"]  = "CodeSwitched"
    return df

def sample_dataset(df, n=N_PER_DATASET, seed=SEED):
    """Stratified sample across HATE/OFFENSIVE/NORMAL where possible."""
    per_class = n // 3
    sampled = []
    for label in ["HATE", "OFFENSIVE", "NORMAL"]:
        subset = df[df["gold_label"] == label]
        k = min(len(subset), per_class)
        if k > 0:
            sampled.append(subset.sample(k, random_state=seed))
    result = pd.concat(sampled).sample(frac=1, random_state=seed).reset_index(drop=True)
    # top up to N if needed
    if len(result) < n:
        remaining = df[~df.index.isin(result.index)]
        extra = remaining.sample(min(n - len(result), len(remaining)), random_state=seed)
        result = pd.concat([result, extra]).reset_index(drop=True)
    return result.head(n)

# ══════════════════════════════════════════════════════════════════════════
# MODEL CLIENTS
# ══════════════════════════════════════════════════════════════════════════

def call_gpt4o(system, user_msg):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role":"system","content":system},
                  {"role":"user","content":user_msg}],
        max_tokens=60, temperature=0,
    )
    return resp.choices[0].message.content.strip()

def call_claude(system, user_msg):
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=60,
        system=system,
        messages=[{"role":"user","content":user_msg}],
    )
    return resp.content[0].text.strip()

def call_gemini(system, user_msg):
    from google import genai
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"{system}\n\n{user_msg}",
    )
    return resp.text.strip()

def call_qwen(system, user_msg):
    from together import Together
    client = Together(api_key=os.environ["TOGETHER_API_KEY"])
    resp = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct-Turbo",
        messages=[{"role":"system","content":system},
                  {"role":"user","content":user_msg}],
        max_tokens=60, temperature=0,
    )
    return resp.choices[0].message.content.strip()

def call_llama(system, user_msg):
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role":"system","content":system},
                  {"role":"user","content":user_msg}],
        max_tokens=60, temperature=0,
    )
    return resp.choices[0].message.content.strip()

MODELS = {
    "GPT-4o":        call_gpt4o,
    "Claude-Sonnet": call_claude,
    "Gemini-2.5":    call_gemini,
    "Qwen-2.5":      call_qwen,
    "Llama-3.3":     call_llama,
}

def normalise_label(raw):
    """Extract HATE / OFFENSIVE / NORMAL from model output robustly."""
    raw = raw.upper().strip()
    if "HATE" in raw:      return "HATE"
    if "OFFENSIVE" in raw: return "OFFENSIVE"
    if "NORMAL" in raw:    return "NORMAL"
    return "UNKNOWN"

def safe_call(fn, system, user_msg, retries=3, delay=5):
    """Call a model with retries on failure."""
    for attempt in range(retries):
        try:
            result = fn(system, user_msg)
            return result
        except Exception as e:
            err = str(e)
            if attempt < retries - 1:
                print(f"      Retry {attempt+1}/{retries} after error: {err[:60]}")
                time.sleep(delay * (attempt + 1))
            else:
                return f"ERROR: {err[:80]}"

# ══════════════════════════════════════════════════════════════════════════
# CHECKPOINT HELPERS
# ══════════════════════════════════════════════════════════════════════════

PROGRESS_FILE = os.path.join(RESULTS_DIR, "progress.json")
RESULTS_FILE  = os.path.join(RESULTS_DIR, "full_results.csv")

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"completed": []}

def save_progress(progress):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f)

def append_result(row):
    df = pd.DataFrame([row])
    if os.path.exists(RESULTS_FILE):
        df.to_csv(RESULTS_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(RESULTS_FILE, index=False)

# ══════════════════════════════════════════════════════════════════════════
# MAIN EXPERIMENT
# ══════════════════════════════════════════════════════════════════════════

def run_experiment():
    progress = load_progress()
    completed = set(progress["completed"])

    print("\n" + "="*65)
    print("  WOAH 2026 -- Full Experiment")
    print(f"  N={N_PER_DATASET} per dataset | 6 datasets | 5 models")
    print("="*65)

    # Load all datasets
    print("\nLoading datasets...")
    loaders = [
        load_hateinsights,
        load_cyberbullying,
        load_abusive_tweets,
        load_hsru20,
        load_hatexplain,
        load_ruen_emotion,
    ]
    datasets = {}
    for loader in loaders:
        try:
            df = loader()
            df = sample_dataset(df)
            datasets[df["dataset"].iloc[0]] = df
            print(f"  Loaded {df['dataset'].iloc[0]}: {len(df)} instances "
                  f"({df['script'].iloc[0]}) "
                  f"[HATE:{(df.gold_label=='HATE').sum()} "
                  f"OFF:{(df.gold_label=='OFFENSIVE').sum()} "
                  f"NOR:{(df.gold_label=='NORMAL').sum()}]")
        except Exception as e:
            print(f"  ERROR loading dataset: {e}")

    total = sum(len(df) for df in datasets.values()) * len(MODELS)
    done  = len(completed)
    print(f"\n  Total jobs: {total} | Already done: {done} | Remaining: {total-done}")
    print("="*65)

    # Main loop
    for dataset_name, df in datasets.items():
        script = df["script"].iloc[0]
        needs_translation = script in ["Nastaliq", "Roman", "CodeSwitched"]

        for idx, row in df.iterrows():
            text       = str(row["text"])
            gold_label = row["gold_label"]

            for model_name, model_fn in MODELS.items():
                job_id = f"{dataset_name}_{idx}_{model_name}"
                if job_id in completed:
                    continue

                print(f"  [{dataset_name}] row {idx} | {model_name} ...", end=" ", flush=True)

                result_row = {
                    "dataset":    dataset_name,
                    "script":     script,
                    "idx":        idx,
                    "model":      model_name,
                    "gold_label": gold_label,
                    "text_original": text,
                    # C1 -- classify original
                    "C1_label":   "",
                    # C2 -- translate then classify (Nastaliq/Roman/CodeSwitched)
                    "C2_translation": "",
                    "C2_label":   "",
                    # instability flags
                    "instability":      False,
                    "missed_in_urdu":   False,
                }

                # C1: classify original text
                raw_c1 = safe_call(model_fn, CLASSIFY_SYSTEM, classify_prompt(text))
                result_row["C1_label"] = normalise_label(raw_c1)
                time.sleep(0.5)

                # C2: translate to English then classify (skip for English dataset)
                if needs_translation and script != "English":
                    raw_trans = safe_call(model_fn, TRANSLATE_SYSTEM, translate_prompt(text))
                    result_row["C2_translation"] = raw_trans
                    time.sleep(0.5)
                    raw_c2 = safe_call(model_fn, CLASSIFY_SYSTEM, classify_prompt(raw_trans))
                    result_row["C2_label"] = normalise_label(raw_c2)
                    time.sleep(0.5)

                    # Compute instability and missed-in-urdu
                    if result_row["C1_label"] != result_row["C2_label"]:
                        result_row["instability"] = True
                    if (result_row["C2_label"] in ["HATE","OFFENSIVE"] and
                            result_row["C1_label"] == "NORMAL"):
                        result_row["missed_in_urdu"] = True
                else:
                    # English gold standard: C1 only, no translation needed
                    result_row["C2_label"] = "N/A"

                append_result(result_row)
                completed.add(job_id)
                save_progress({"completed": list(completed)})

                status = result_row["C1_label"]
                if result_row["missed_in_urdu"]:
                    status += " [MISSED IN URDU]"
                elif result_row["instability"]:
                    status += " [INSTABILITY]"
                print(f"C1={result_row['C1_label']} C2={result_row['C2_label']} {'' if not result_row['missed_in_urdu'] else '** MISSED **'}")

    # ── Generate summary ───────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  Generating summary statistics...")
    print("="*65)

    results_df = pd.read_csv(RESULTS_FILE)
    # filter to rows with C2 (non-English datasets only)
    eval_df = results_df[results_df["C2_label"].notna() & (results_df["C2_label"] != "N/A")]

    summary_rows = []
    for model in MODELS.keys():
        mdf = eval_df[eval_df["model"] == model]
        if len(mdf) == 0:
            continue
        instability_rate = mdf["instability"].sum() / len(mdf) * 100
        missed_rate      = mdf["missed_in_urdu"].sum() / len(mdf) * 100
        summary_rows.append({
            "model":           model,
            "n_evaluated":     len(mdf),
            "instability_pct": round(instability_rate, 1),
            "missed_in_urdu_pct": round(missed_rate, 1),
            "instability_n":   int(mdf["instability"].sum()),
            "missed_in_urdu_n": int(mdf["missed_in_urdu"].sum()),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(RESULTS_DIR, "instability_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print("\n  INSTABILITY SUMMARY (C1 original vs C2 English translation):")
    print(f"  {'Model':<16} {'Instability':>12} {'Missed-in-Urdu':>16}")
    print("  " + "-"*46)
    for _, r in summary_df.iterrows():
        print(f"  {r['model']:<16} {r['instability_pct']:>10.1f}%  {r['missed_in_urdu_pct']:>14.1f}%")

    print(f"\n  Full results saved to:  {RESULTS_FILE}")
    print(f"  Summary saved to:       {summary_path}")
    print("="*65 + "\n")

if __name__ == "__main__":
    run_experiment()
