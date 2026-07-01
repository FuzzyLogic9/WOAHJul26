"""
full_experiment.py  --  WOAH 2026
==================================
5 models x 6 datasets x 2 conditions (C1 original + C2 translated)
Stratified sample of N_PER_DATASET per dataset.

Features:
  - Live progress bar with ETA
  - Per-model cost tracking (warns when nearing budget)
  - Bulletproof checkpoint: resume from exactly where you stopped
  - All results saved row-by-row (no data lost on crash/interrupt)
  - Llama uses 3.1-8B (14,400 RPD free) not 70B (1,000 RPD)

Run:
  python full_experiment.py

Set keys first (in same terminal):
  set OPENAI_API_KEY=...
  set ANTHROPIC_API_KEY=...
  set GOOGLE_API_KEY=...
  set TOGETHER_API_KEY=...
  set GROQ_API_KEY=...
"""

# ── Suppress all warnings ─────────────────────────────────────────────────
import warnings, logging, os, sys
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ["PYTHONWARNINGS"] = "ignore"

import time, json, random, datetime
import pandas as pd

# ══════════════════════════════════════════════════════════════════════════
# CONFIG -- edit these before running
# ══════════════════════════════════════════════════════════════════════════
WOAH          = r"C:\Users\Fawzia\WOAH"
RESULTS_DIR   = os.path.join(WOAH, "results")
N_PER_DATASET = 1000         # ~6,000 total across 6 datasets
SEED          = 42

# Cost budget alerts (USD) -- script warns but does NOT stop
# Set to 0 to disable
BUDGET_LIMIT = {
    "GPT-4o":        20.00,
    "Claude-Sonnet": 20.00,
    "Gemini-2.5":    10.00,
    "Qwen-2.5":       5.00,
    "Llama-3.1":      0.00,   # free tier
}

# Cost per 1M tokens (input/output) -- approximate April 2026 rates
COST_PER_1M = {
    "GPT-4o":        (2.50,  10.00),
    "Claude-Sonnet": (3.00,  15.00),
    "Gemini-2.5":    (0.15,   0.60),
    "Qwen-2.5":      (0.18,   0.18),
    "Llama-3.1":     (0.05,   0.08),
}

os.makedirs(RESULTS_DIR, exist_ok=True)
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
def classify_prompt(text): return f"Post: {text}"
def translate_prompt(text): return f"Urdu post: {text}"

# ══════════════════════════════════════════════════════════════════════════
# PROGRESS DISPLAY
# ══════════════════════════════════════════════════════════════════════════
class Progress:
    def __init__(self, total):
        self.total     = total
        self.done      = 0
        self.start     = time.time()
        self.costs     = {m: 0.0 for m in BUDGET_LIMIT}
        self.tokens    = {m: {"in": 0, "out": 0} for m in BUDGET_LIMIT}
        self.errors    = 0
        self.bar_width = 40

    def update(self, model=None, in_tokens=0, out_tokens=0, error=False):
        self.done += 1
        if error:
            self.errors += 1
        if model and model in self.costs:
            rate_in, rate_out = COST_PER_1M[model]
            cost = (in_tokens / 1_000_000 * rate_in +
                    out_tokens / 1_000_000 * rate_out)
            self.costs[model]       += cost
            self.tokens[model]["in"]  += in_tokens
            self.tokens[model]["out"] += out_tokens
        self._print()

    def _print(self):
        pct      = self.done / self.total
        filled   = int(self.bar_width * pct)
        bar      = "█" * filled + "░" * (self.bar_width - filled)
        elapsed  = time.time() - self.start
        eta_secs = (elapsed / self.done * (self.total - self.done)
                    if self.done > 0 else 0)
        eta      = str(datetime.timedelta(seconds=int(eta_secs)))
        total_cost = sum(self.costs.values())

        # build cost warning string
        warnings_str = ""
        for m, spent in self.costs.items():
            limit = BUDGET_LIMIT[m]
            if limit > 0 and spent >= limit * 0.8:
                warnings_str += f"  !! {m} at ${spent:.2f} / ${limit:.2f} BUDGET\n"

        line = (f"\r  [{bar}] {pct*100:5.1f}%  "
                f"{self.done}/{self.total}  "
                f"ETA {eta}  "
                f"Cost ${total_cost:.3f}  "
                f"Errors {self.errors}")
        print(line, end="", flush=True)
        if warnings_str:
            print(f"\n{warnings_str}", end="", flush=True)

    def summary(self):
        print("\n\n" + "="*65)
        print("  COST SUMMARY")
        print("="*65)
        for model, cost in self.costs.items():
            tok_in  = self.tokens[model]["in"]
            tok_out = self.tokens[model]["out"]
            print(f"  {model:<16}  ${cost:.4f}  "
                  f"({tok_in:,} in / {tok_out:,} out tokens)")
        print(f"  {'TOTAL':<16}  ${sum(self.costs.values()):.4f}")
        print("="*65)

# ══════════════════════════════════════════════════════════════════════════
# DATASET LOADERS
# ══════════════════════════════════════════════════════════════════════════
def load_hateinsights():
    df = pd.read_excel(os.path.join(WOAH, "HS_Urdu.xlsx"))
    text_col  = next(c for c in df.columns if any(k in c.lower() for k in ["text","tweet"]))
    label_col = next(c for c in df.columns if any(k in c.lower() for k in ["label","class"]))
    lm = {"h":"HATE","hate":"HATE","o":"OFFENSIVE","offensive":"OFFENSIVE",
          "n":"NORMAL","normal":"NORMAL","1":"HATE","0":"NORMAL","2":"OFFENSIVE"}
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text","gold_label"]
    df["gold_label"] = df["gold_label"].astype(str).str.lower().str.strip().map(
        lambda x: lm.get(x,"NORMAL"))
    df["dataset"] = "HateInsights"
    df["script"]  = "Nastaliq"
    return df

def load_cyberbullying():
    import glob
    base  = os.path.join(WOAH, "cyberbullyingcorpus-main")
    files = glob.glob(os.path.join(base,"**","*.xlsx"), recursive=True)
    if not files:
        files = glob.glob(os.path.join(base,"**","*.csv"), recursive=True)
    df = pd.read_excel(files[0]) if files[0].endswith("xlsx") else pd.read_csv(files[0])
    text_col  = next(c for c in df.columns if any(k in c.lower()
        for k in ["text","tweet","post","preprocessed"]))
    label_col = next(c for c in df.columns if any(k in c.lower()
        for k in ["label","class"]))
    lm = {"none":"NORMAL","normal":"NORMAL","0":"NORMAL","insult":"OFFENSIVE",
          "offensive":"OFFENSIVE","namecalling":"OFFENSIVE","profane":"OFFENSIVE",
          "curse":"OFFENSIVE","spam":"NORMAL","threat":"HATE","hate":"HATE",
          "1":"HATE","bullying":"HATE"}
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text","gold_label"]
    df["gold_label"] = df["gold_label"].astype(str).str.lower().str.strip().map(
        lambda x: lm.get(x,"NORMAL"))
    df["dataset"] = "Cyberbullying"
    df["script"]  = "Nastaliq"
    return df

def load_abusive_tweets():
    import glob
    base  = os.path.join(WOAH, "abusive_tweets_Urdu")
    files = (glob.glob(os.path.join(base,"*.csv")) +
             glob.glob(os.path.join(base,"*.xlsx")))
    df = pd.read_csv(files[0]) if files[0].endswith("csv") else pd.read_excel(files[0])
    text_col  = next(c for c in df.columns if any(k in c.lower()
        for k in ["tweet","text","post"]))
    label_col = next(c for c in df.columns if any(k in c.lower()
        for k in ["label","class"]))
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text","gold_label"]
    df["gold_label"] = df["gold_label"].astype(str).str.strip().map(
        lambda x: "HATE" if x in ["1","abusive","hate"] else "NORMAL")
    df["dataset"] = "AbusiveTweets"
    df["script"]  = "Nastaliq"
    return df

def load_hsru20():
    df = pd.read_excel(os.path.join(WOAH, "archive",
        "Hate Speech Roman Urdu (HS-RU-20).xlsx"))
    df = df[["Sentence","Neutral (N) / Hostile (H)"]].dropna()
    df.columns = ["text","gold_label"]
    df["gold_label"] = df["gold_label"].astype(str).str.strip().map(
        lambda x: "HATE" if x.upper()=="H" else "NORMAL")
    df["dataset"] = "HS-RU-20"
    df["script"]  = "Roman"
    return df

def load_hatexplain():
    import json as _json
    with open(os.path.join(WOAH,"hatexplaindata","hatexplain.json"),
              "r", encoding="utf-8") as f:
        data = _json.load(f)
    lm = {"hatespeech":"HATE","offensive":"OFFENSIVE","normal":"NORMAL"}
    rows = []
    for item in data.values():
        text     = " ".join(item["post_tokens"])
        labels   = [a["label"] for a in item["annotators"]]
        majority = max(set(labels), key=labels.count)
        rows.append({"text":text,"gold_label":lm.get(majority,"NORMAL")})
    df = pd.DataFrame(rows)
    df["dataset"] = "HateXplain"
    df["script"]  = "English"
    return df

def load_ruen_emotion():
    df = pd.read_excel(os.path.join(WOAH,"RU-EN-Emotion-Dataset.xlsx"))
    df = df[["Tweets","Level 2"]].dropna()
    df.columns = ["text","gold_label"]
    em = {"anger":"OFFENSIVE","disgust":"OFFENSIVE","fear":"NORMAL",
          "joy":"NORMAL","sadness":"NORMAL","surprise":"NORMAL",
          "hate":"HATE","offensive":"OFFENSIVE","normal":"NORMAL"}
    df["gold_label"] = df["gold_label"].astype(str).str.lower().str.strip().map(
        lambda x: em.get(x,"NORMAL"))
    df["dataset"] = "RU-EN-Emotion"
    df["script"]  = "CodeSwitched"
    return df

def sample_dataset(df, n=N_PER_DATASET, seed=SEED):
    per_class = n // 3
    sampled   = []
    for label in ["HATE","OFFENSIVE","NORMAL"]:
        sub = df[df["gold_label"]==label]
        k   = min(len(sub), per_class)
        if k > 0:
            sampled.append(sub.sample(k, random_state=seed))
    result = pd.concat(sampled).sample(frac=1, random_state=seed).reset_index(drop=True)
    if len(result) < n:
        remaining = df[~df.index.isin(result.index)]
        extra = remaining.sample(
            min(n-len(result), len(remaining)), random_state=seed)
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
        max_tokens=80, temperature=0,
    )
    usage = resp.usage
    return resp.choices[0].message.content.strip(), usage.prompt_tokens, usage.completion_tokens

def call_claude(system, user_msg):
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    resp = client.messages.create(
        model="claude-sonnet-4-6", max_tokens=80,
        system=system,
        messages=[{"role":"user","content":user_msg}],
    )
    return (resp.content[0].text.strip(),
            resp.usage.input_tokens, resp.usage.output_tokens)

def call_gemini(system, user_msg):
    from google import genai
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"{system}\n\n{user_msg}",
    )
    # gemini doesn't always return usage -- estimate
    text = resp.text.strip()
    est_in  = len(f"{system}\n\n{user_msg}") // 4
    est_out = len(text) // 4
    return text, est_in, est_out

def call_qwen(system, user_msg):
    from together import Together
    client = Together(api_key=os.environ["TOGETHER_API_KEY"])
    resp = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct-Turbo",
        messages=[{"role":"system","content":system},
                  {"role":"user","content":user_msg}],
        max_tokens=80, temperature=0,
    )
    usage = resp.usage
    return (resp.choices[0].message.content.strip(),
            usage.prompt_tokens, usage.completion_tokens)

def call_llama(system, user_msg):
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model="llama-3.1-8b-instant",   # 14,400 RPD free vs 1,000 for 70B
        messages=[{"role":"system","content":system},
                  {"role":"user","content":user_msg}],
        max_tokens=80, temperature=0,
    )
    usage = resp.usage
    return (resp.choices[0].message.content.strip(),
            usage.prompt_tokens, usage.completion_tokens)

MODELS = {
    "GPT-4o":        call_gpt4o,
    "Claude-Sonnet": call_claude,
    "Gemini-2.5":    call_gemini,
    "Qwen-2.5":      call_qwen,
    "Llama-3.1":     call_llama,
}

def normalise(raw):
    r = raw.upper().strip()
    if "HATE"      in r: return "HATE"
    if "OFFENSIVE" in r: return "OFFENSIVE"
    if "NORMAL"    in r: return "NORMAL"
    return "UNKNOWN"

def safe_call(fn, system, user_msg, retries=3, delay=5):
    for attempt in range(retries):
        try:
            return fn(system, user_msg)
        except Exception as e:
            err = str(e)
            if attempt < retries-1:
                time.sleep(delay * (attempt+1))
            else:
                return f"ERROR:{err[:60]}", 0, 0

# ══════════════════════════════════════════════════════════════════════════
# CHECKPOINT
# ══════════════════════════════════════════════════════════════════════════
PROGRESS_FILE = os.path.join(RESULTS_DIR, "progress.json")
RESULTS_FILE  = os.path.join(RESULTS_DIR, "full_results.csv")
COST_FILE     = os.path.join(RESULTS_DIR, "cost_tracker.json")

def load_checkpoint():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return set(json.load(f).get("completed", []))
    return set()

def save_checkpoint(completed):
    with open(PROGRESS_FILE, "w") as f:
        json.dump({"completed": list(completed),
                   "last_saved": datetime.datetime.now().isoformat()}, f)

def append_row(row):
    df = pd.DataFrame([row])
    write_header = not os.path.exists(RESULTS_FILE)
    df.to_csv(RESULTS_FILE, mode="a", header=write_header, index=False)

def load_costs():
    if os.path.exists(COST_FILE):
        with open(COST_FILE) as f:
            return json.load(f)
    return {m: 0.0 for m in MODELS}

def save_costs(costs):
    with open(COST_FILE, "w") as f:
        json.dump(costs, f)

# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def run():
    completed  = load_checkpoint()
    saved_costs = load_costs()

    print("\n" + "="*65)
    print("  WOAH 2026 -- Full Experiment")
    print(f"  N={N_PER_DATASET} per dataset | 6 datasets | 5 models")
    print("="*65)

    # Load datasets
    print("\nLoading datasets...")
    loaders = [load_hateinsights, load_cyberbullying, load_abusive_tweets,
               load_hsru20, load_hatexplain, load_ruen_emotion]
    datasets = {}
    for loader in loaders:
        try:
            df   = loader()
            df   = sample_dataset(df)
            name = df["dataset"].iloc[0]
            datasets[name] = df
            print(f"  OK  {name:<18} {len(df):>5} rows  "
                  f"({df['script'].iloc[0]})  "
                  f"HATE:{(df.gold_label=='HATE').sum():>4}  "
                  f"OFF:{(df.gold_label=='OFFENSIVE').sum():>4}  "
                  f"NOR:{(df.gold_label=='NORMAL').sum():>4}")
        except Exception as e:
            print(f"  !!  ERROR loading: {e}")

    # Count total jobs
    needs_translation = lambda s: s in ["Nastaliq","Roman","CodeSwitched"]
    total_jobs = 0
    for name, df in datasets.items():
        script = df["script"].iloc[0]
        calls_per_row = 3 if needs_translation(script) else 1  # C1 + translate + C2classify
        total_jobs += len(df) * len(MODELS) * calls_per_row

    already_done = len(completed)
    print(f"\n  Total API calls : {total_jobs:,}")
    print(f"  Already done    : {already_done:,}")
    print(f"  Remaining       : {total_jobs - already_done:,}")
    if already_done > 0:
        print(f"  Resuming from checkpoint...")
    print("="*65 + "\n")

    # Count completed rows for progress bar (each row = 1 progress tick)
    total_rows = sum(len(df) * len(MODELS) for df in datasets.values())
    prog = Progress(total_rows)
    prog.costs = saved_costs.copy()

    try:
        for dataset_name, df in datasets.items():
            script     = df["script"].iloc[0]
            do_translate = needs_translation(script)

            for idx, row in df.iterrows():
                text       = str(row["text"])
                gold_label = row["gold_label"]

                for model_name, model_fn in MODELS.items():
                    job_id = f"{dataset_name}__{idx}__{model_name}"
                    if job_id in completed:
                        prog.done += 1   # count already-done silently
                        continue

                    result = {
                        "dataset":       dataset_name,
                        "script":        script,
                        "row_idx":       idx,
                        "model":         model_name,
                        "gold_label":    gold_label,
                        "text_original": text[:500],  # truncate for CSV safety
                        "C1_label":      "",
                        "C2_translation":"",
                        "C2_label":      "N/A",
                        "instability":   False,
                        "missed_in_urdu":False,
                        "error":         False,
                    }

                    # C1: classify original
                    raw, tok_in, tok_out = safe_call(
                        model_fn, CLASSIFY_SYSTEM, classify_prompt(text))
                    is_error = raw.startswith("ERROR:")
                    result["C1_label"] = normalise(raw) if not is_error else "ERROR"
                    result["error"]    = is_error
                    time.sleep(0.4)

                    # C2: translate then classify (non-English only)
                    if do_translate and not is_error:
                        raw_t, ti2, to2 = safe_call(
                            model_fn, TRANSLATE_SYSTEM, translate_prompt(text))
                        tok_in  += ti2
                        tok_out += to2
                        time.sleep(0.4)

                        if not raw_t.startswith("ERROR:"):
                            result["C2_translation"] = raw_t[:500]
                            raw_c2, ti3, to3 = safe_call(
                                model_fn, CLASSIFY_SYSTEM, classify_prompt(raw_t))
                            tok_in  += ti3
                            tok_out += to3
                            result["C2_label"] = normalise(raw_c2)
                            time.sleep(0.4)

                            # Compute metrics
                            if result["C1_label"] != result["C2_label"]:
                                result["instability"] = True
                            if (result["C2_label"] in ["HATE","OFFENSIVE"] and
                                    result["C1_label"] == "NORMAL"):
                                result["missed_in_urdu"] = True

                    # Save row immediately
                    append_row(result)
                    completed.add(job_id)

                    # Update progress and costs
                    prog.update(model=model_name, in_tokens=tok_in,
                                out_tokens=tok_out, error=is_error)

                    # Save checkpoint every 50 rows
                    if prog.done % 50 == 0:
                        save_checkpoint(completed)
                        save_costs(prog.costs)

    except KeyboardInterrupt:
        print("\n\n  Interrupted -- saving checkpoint...")

    finally:
        save_checkpoint(completed)
        save_costs(prog.costs)
        prog.summary()

        # Generate instability summary
        if os.path.exists(RESULTS_FILE):
            rdf   = pd.read_csv(RESULTS_FILE)
            edf   = rdf[(rdf["C2_label"].notna()) & (rdf["C2_label"] != "N/A")]
            rows  = []
            for m in MODELS:
                mdf = edf[edf["model"]==m]
                if len(mdf)==0: continue
                rows.append({
                    "model":              m,
                    "n":                  len(mdf),
                    "instability_pct":    round(mdf["instability"].sum()/len(mdf)*100,1),
                    "missed_in_urdu_pct": round(mdf["missed_in_urdu"].sum()/len(mdf)*100,1),
                    "instability_n":      int(mdf["instability"].sum()),
                    "missed_n":           int(mdf["missed_in_urdu"].sum()),
                    "errors":             int(mdf["error"].sum()),
                })
            sdf = pd.DataFrame(rows)
            spath = os.path.join(RESULTS_DIR,"instability_summary.csv")
            sdf.to_csv(spath, index=False)

            print("\n  INSTABILITY SUMMARY")
            print(f"  {'Model':<16} {'N':>6} {'Instability':>12} {'Missed-in-Urdu':>16}")
            print("  " + "-"*54)
            for _, r in sdf.iterrows():
                print(f"  {r['model']:<16} {r['n']:>6,} "
                      f"{r['instability_pct']:>10.1f}%  "
                      f"{r['missed_in_urdu_pct']:>14.1f}%")

        print(f"\n  Results : {RESULTS_FILE}")
        print(f"  Summary : {os.path.join(RESULTS_DIR,'instability_summary.csv')}")
        print(f"  Costs   : {COST_FILE}")
        print("="*65 + "\n")

if __name__ == "__main__":
    run()
