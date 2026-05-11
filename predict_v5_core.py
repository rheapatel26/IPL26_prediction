"""
IPL Predictor v5 — Fixed data leakage, rolling features, venue/home advantage
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import warnings, random
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════
# PHASE 1: Load & build match-level data
# ═══════════════════════════════════════════
print("Loading data...")
df = pd.read_csv("/Users/rheapatel/ipl predictor/IPL.csv", low_memory=False)

# Build match-level dataframe
match_raw = df.groupby("match_id").first().reset_index()
match_df = match_raw[["match_id","batting_team","bowling_team","toss_winner",
    "toss_decision","venue","city","date","match_won_by","season"]].copy()
match_df.columns = ["match_id","team1","team2","toss_winner","toss_decision",
    "venue","city","date","winner","season"]
match_df = match_df.dropna(subset=["winner"])
match_df["date"] = pd.to_datetime(match_df["date"])
match_df = match_df.sort_values("date").reset_index(drop=True)

# Compute first innings score per match
first_inn = df[df["innings"]==1].groupby("match_id")["team_runs"].max().reset_index()
first_inn.columns = ["match_id","first_innings_score"]
match_df = match_df.merge(first_inn, on="match_id", how="left")

# Normalize team names
name_map = {"Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Delhi Daredevils": "Delhi Capitals", "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Pune Warriors": "Pune Warriors India"}
for col in ["team1","team2","toss_winner","winner"]:
    match_df[col] = match_df[col].replace(name_map)

# Home city mapping
HOME_CITY = {
    "Mumbai Indians": ["Mumbai"], "Chennai Super Kings": ["Chennai"],
    "Kolkata Knight Riders": ["Kolkata"], "Royal Challengers Bengaluru": ["Bangalore","Bengaluru"],
    "Rajasthan Royals": ["Jaipur"], "Sunrisers Hyderabad": ["Hyderabad"],
    "Delhi Capitals": ["Delhi"], "Punjab Kings": ["Mohali","Mullanpur","Chandigarh","New Chandigarh"],
    "Gujarat Titans": ["Ahmedabad"], "Lucknow Super Giants": ["Lucknow"],
}

print(f"Total matches: {len(match_df)}")

# ═══════════════════════════════════════════
# PHASE 2: Rolling feature engineering
# ═══════════════════════════════════════════
print("Computing rolling features (no leakage)...")

K_ELO = 32
elo_ratings = {}
team_results = {}   # team -> list of (date, win_bool)
h2h_results = {}    # (t1,t2) -> list of win_bool for t1
venue_results = {}  # (team, venue) -> list of win_bool

# Storage for features
features_list = []

for idx, row in match_df.iterrows():
    t1, t2 = row["team1"], row["team2"]
    winner = row["winner"]
    venue = row["venue"]
    city = str(row["city"])
    toss_w = row["toss_winner"]
    toss_d = row["toss_decision"]

    # --- ELO (rolling, before this match) ---
    elo1 = elo_ratings.get(t1, 1000)
    elo2 = elo_ratings.get(t2, 1000)
    elo_diff = elo1 - elo2
    elo_prob_t1 = 1 / (1 + 10**((elo2 - elo1)/400))

    # --- Rolling win rate (all history before this match) ---
    t1_hist = team_results.get(t1, [])
    t2_hist = team_results.get(t2, [])
    t1_win_rate = np.mean([w for _,w in t1_hist]) if t1_hist else 0.5
    t2_win_rate = np.mean([w for _,w in t2_hist]) if t2_hist else 0.5

    # --- Recent form (last 5 matches before this match) ---
    t1_recent = [w for _,w in t1_hist[-5:]] if t1_hist else []
    t2_recent = [w for _,w in t2_hist[-5:]] if t2_hist else []
    t1_form = np.mean(t1_recent) if t1_recent else 0.5
    t2_form = np.mean(t2_recent) if t2_recent else 0.5

    # --- Rolling H2H (before this match) ---
    key_h2h = tuple(sorted([t1, t2]))
    h2h_hist = h2h_results.get(key_h2h, [])
    # h2h from t1's perspective
    t1_h2h_wins = sum(1 for w in h2h_hist if w == t1)
    t1_h2h_rate = t1_h2h_wins / len(h2h_hist) if h2h_hist else 0.5

    # --- Venue win % (before this match) ---
    t1_venue = venue_results.get((t1, venue), [])
    t2_venue = venue_results.get((t2, venue), [])
    t1_venue_rate = np.mean(t1_venue) if t1_venue else 0.5
    t2_venue_rate = np.mean(t2_venue) if t2_venue else 0.5

    # --- Home advantage ---
    t1_home = 1 if any(c.lower() in city.lower() for c in HOME_CITY.get(t1, [])) else 0
    t2_home = 1 if any(c.lower() in city.lower() for c in HOME_CITY.get(t2, [])) else 0

    # --- Toss ---
    t1_won_toss = 1 if toss_w == t1 else 0
    toss_is_bat = 1 if toss_d == "bat" else 0

    # --- Season phase ---
    month = row["date"].month
    day = row["date"].day
    season_phase = (month - 3) * 30 + day  # rough day-of-season

    # --- Target ---
    t1_won = 1 if winner == t1 else 0

    features_list.append({
        "match_id": row["match_id"],
        "team1": t1, "team2": t2, "winner": winner,
        "date": row["date"], "season": row["season"],
        # Features
        "elo_diff": elo_diff,
        "elo_prob_t1": elo_prob_t1,
        "t1_win_rate": t1_win_rate,
        "t2_win_rate": t2_win_rate,
        "t1_form": t1_form,
        "t2_form": t2_form,
        "t1_h2h_rate": t1_h2h_rate,
        "t1_venue_rate": t1_venue_rate,
        "t2_venue_rate": t2_venue_rate,
        "t1_home": t1_home,
        "t2_home": t2_home,
        "t1_won_toss": t1_won_toss,
        "toss_is_bat": toss_is_bat,
        "season_phase": season_phase,
        "win_rate_diff": t1_win_rate - t2_win_rate,
        "form_diff": t1_form - t2_form,
        # Target
        "t1_won": t1_won,
    })

    # --- UPDATE after match (for next iteration) ---
    t1_win = 1 if winner == t1 else 0
    t2_win = 1 if winner == t2 else 0

    team_results.setdefault(t1, []).append((row["date"], t1_win))
    team_results.setdefault(t2, []).append((row["date"], t2_win))

    # Update ELO
    w_elo = elo_ratings.get(winner, 1000)
    loser = t2 if winner == t1 else t1
    l_elo = elo_ratings.get(loser, 1000)
    exp_w = 1 / (1 + 10**((l_elo - w_elo)/400))
    elo_ratings[winner] = w_elo + K_ELO * (1 - exp_w)
    elo_ratings[loser] = l_elo + K_ELO * (0 - (1 - exp_w))

    # Update H2H
    h2h_results.setdefault(key_h2h, []).append(winner)

    # Update venue
    venue_results.setdefault((t1, venue), []).append(t1_win)
    venue_results.setdefault((t2, venue), []).append(t2_win)

feat_df = pd.DataFrame(features_list)
print(f"Feature matrix: {feat_df.shape}")

# ═══════════════════════════════════════════
# PHASE 3: Model training (chronological split)
# ═══════════════════════════════════════════
print("\nTraining models...")

FEATURE_COLS = ["elo_diff","elo_prob_t1","t1_win_rate","t2_win_rate",
    "t1_form","t2_form","t1_h2h_rate","t1_venue_rate","t2_venue_rate",
    "t1_home","t2_home","t1_won_toss","toss_is_bat","season_phase",
    "win_rate_diff","form_diff"]

# Chronological split: train on everything before 2025, test on 2025
train_mask = feat_df["date"] < "2025-01-01"
test_mask = (feat_df["date"] >= "2025-01-01") & (feat_df["date"] < "2026-01-01")

X_train = feat_df.loc[train_mask, FEATURE_COLS]
y_train = feat_df.loc[train_mask, "t1_won"]
X_test = feat_df.loc[test_mask, FEATURE_COLS]
y_test = feat_df.loc[test_mask, "t1_won"]

print(f"Train: {len(X_train)} matches (2008-2024)")
print(f"Test:  {len(X_test)} matches (2025 season)")

# Scale features
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Train multiple models
lr = LogisticRegression(max_iter=1000, C=0.5)
lr.fit(X_train_s, y_train)
lr_acc = lr.score(X_test_s, y_test) * 100

xgb_model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss")
xgb_model.fit(X_train_s, y_train)
xgb_acc = xgb_model.score(X_test_s, y_test) * 100

gb = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
    subsample=0.8, random_state=42)
gb.fit(X_train_s, y_train)
gb_acc = gb.score(X_test_s, y_test) * 100

print(f"\n  Logistic Regression:  {lr_acc:.1f}%")
print(f"  XGBoost:             {xgb_acc:.1f}%")
print(f"  Gradient Boosting:   {gb_acc:.1f}%")

# Build ensemble (soft voting)
ensemble = VotingClassifier(estimators=[
    ("lr", LogisticRegression(max_iter=1000, C=0.5)),
    ("xgb", xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss")),
    ("gb", GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=42)),
], voting="soft")
ensemble.fit(X_train_s, y_train)
ens_acc = ensemble.score(X_test_s, y_test) * 100
print(f"  Ensemble (voting):   {ens_acc:.1f}%")

# Pick best
results_map = {"Logistic Regression": (lr_acc, lr), "XGBoost": (xgb_acc, xgb_model),
    "Gradient Boosting": (gb_acc, gb), "Ensemble": (ens_acc, ensemble)}
best_name = max(results_map, key=lambda k: results_map[k][0])
best_acc, best_model = results_map[best_name]
print(f"\n✅ Best model: {best_name} — {best_acc:.1f}% on 2025 season")

# Retrain best on ALL data (2008-2025) for 2026 predictions
X_all = feat_df.loc[feat_df["date"] < "2026-01-01", FEATURE_COLS]
y_all = feat_df.loc[feat_df["date"] < "2026-01-01", "t1_won"]
scaler_final = StandardScaler()
X_all_s = scaler_final.fit_transform(X_all)

# Retrain the best architecture on full data
if best_name == "Logistic Regression":
    final_model = LogisticRegression(max_iter=1000, C=0.5)
elif best_name == "XGBoost":
    final_model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss")
elif best_name == "Gradient Boosting":
    final_model = GradientBoostingClassifier(n_estimators=150, max_depth=3,
        learning_rate=0.05, subsample=0.8, random_state=42)
else:
    final_model = VotingClassifier(estimators=[
        ("lr", LogisticRegression(max_iter=1000, C=0.5)),
        ("xgb", xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss")),
        ("gb", GradientBoostingClassifier(n_estimators=150, max_depth=3,
            learning_rate=0.05, subsample=0.8, random_state=42)),
    ], voting="soft")
final_model.fit(X_all_s, y_all)

# Save state for predictions
print("\n✅ Model trained on 2008-2025. Ready for 2026 predictions.")
print(f"   Final ELO ratings (end of 2025 training data):")
current_teams = ["Sunrisers Hyderabad","Gujarat Titans","Punjab Kings",
    "Royal Challengers Bengaluru","Rajasthan Royals","Chennai Super Kings",
    "Kolkata Knight Riders","Delhi Capitals","Mumbai Indians","Lucknow Super Giants"]
for t in sorted(current_teams, key=lambda x: elo_ratings.get(x,1000), reverse=True):
    print(f"   {t:<35} ELO: {elo_ratings.get(t,1000):.0f}")
