import pickle, pandas as pd

with open("output/paper_trades/cache/scored_cache.pkl", "rb") as f:
    cache = pickle.load(f)

sig = cache["sig_df"]
up = sig[sig["status"] != "finished"].copy()
up = up[up["score"] >= 50]

# dedup per match_id
up = up.sort_values("score", ascending=False).drop_duplicates(subset=["match_id"], keep="first")

# dedup by team pair
up["_home"] = up["match_id"].str.split("|").str[2]
up["_away"] = up["match_id"].str.split("|").str[3]
up["_teams"] = up["_home"] + "|" + up["_away"]
up = up.sort_values("score", ascending=False).drop_duplicates(subset=["_teams"], keep="first")

# parse date
up["date"] = pd.to_datetime(up["match_id"].str.split("|").str[0], errors="coerce")
up["ko"] = up["match_id"].str.split("|").str[1]

# filter today and future (>= 2026-02-23)
up = up[up["date"] >= "2026-02-23"].sort_values(["date", "ko", "score"], ascending=[True, True, False])

print(f"Total upcoming matches score>=50 from today onwards: {len(up)}")
print(f"Date range: {up['date'].min().strftime('%Y-%m-%d')} to {up['date'].max().strftime('%Y-%m-%d')}")
print()

rows = []
for d, grp in up.groupby("date"):
    ds = d.strftime("%Y-%m-%d (%A)")
    print(f"=== {ds} === ({len(grp)} matches)")
    for _, r in grp.iterrows():
        home = r["_home"]; away = r["_away"]
        print(f"  [{r['score']:>3}] {r['ko']}  {home} vs {away} | "
              f"{r['outcome']} @ {r['close_odds']:.2f} | {r['signal_type']} | {r['league']}")
        rows.append({
            "date": d.strftime("%Y-%m-%d"), "kick_off": r["ko"],
            "home": home, "away": away, "outcome": r["outcome"],
            "odds": round(r["close_odds"], 2), "score": int(r["score"]),
            "signal_type": r["signal_type"], "league": r["league"],
            "country": r["country"], "signals": r["signals"],
        })
    print()

out = pd.DataFrame(rows)
out.to_csv("output/paper_trades/upcoming_signals.csv", index=False, sep=";")
print(f"Saved: output/paper_trades/upcoming_signals.csv ({len(out)} rows)")
