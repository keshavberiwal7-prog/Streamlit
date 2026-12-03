import pandas as pd, numpy as np, joblib, json
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

SRC = "train_1.csv"   # put the CSV next to this script
df = pd.read_csv(SRC)

# ---------- cleaning ----------
df = df.drop(columns=["Unnamed: 0", "New_Price"])
num = lambda s: s.str.extract(r"([\d.]+)")[0].astype(float)
df["Mileage"] = df["Mileage"].where(~df["Mileage"].str.contains("km/kg", na=False))  # mixed unit -> NaN
df["Mileage"] = num(df["Mileage"]); df["Engine"] = num(df["Engine"]); df["Power"] = num(df["Power"])
df.loc[df["Mileage"] == 0, "Mileage"] = np.nan                      # impossible zero mileage
df = df[df["Fuel_Type"] != "Electric"]                              # only 2 rows
df = df[df["Kilometers_Driven"] < 500_000]                          # typo-level outliers (incl. 6.5M km)
df["Brand"] = df["Name"].str.split().str[0].str.title().replace({"Land": "Land Rover", "Isuzu": "Isuzu"})
df["Car_Age"] = 2019 - df["Year"]                                   # dataset's latest year is 2019
df["Owner_Type"] = df["Owner_Type"].replace({"Fourth & Above": "Third & Above", "Third": "Third & Above"})
df = df.drop(columns=["Name", "Year"])
print("rows after cleaning:", len(df))

X = df.drop(columns="Price"); y = np.log1p(df["Price"])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

numeric = ["Kilometers_Driven", "Mileage", "Engine", "Power", "Seats", "Car_Age"]
categ = ["Location", "Fuel_Type", "Transmission", "Owner_Type", "Brand"]
pre_lin = ColumnTransformer([
    ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), numeric),
    ("c", OneHotEncoder(handle_unknown="ignore"), categ)])
pre_tree = ColumnTransformer([
    ("n", SimpleImputer(strategy="median"), numeric),
    ("c", OneHotEncoder(handle_unknown="ignore"), categ)])

models = {
    "Ridge Regression": Pipeline([("p", pre_lin), ("m", Ridge(alpha=1.0))]),
    "Random Forest": Pipeline([("p", pre_tree), ("m", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))]),
    "Gradient Boosting": Pipeline([("p", pre_tree), ("m", GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=42))]),
}
res = {}
kf = KFold(5, shuffle=True, random_state=42)
for name, pipe in models.items():
    cv = cross_val_score(pipe, Xtr, ytr, cv=kf, scoring="r2")
    pipe.fit(Xtr, ytr)
    p = np.expm1(pipe.predict(Xte)); t = np.expm1(yte)
    res[name] = dict(cv_r2=round(cv.mean(), 4), r2=round(r2_score(t, p), 4),
                     rmse=round(mean_squared_error(t, p) ** 0.5, 3), mae=round(mean_absolute_error(t, p), 3),
                     r2_log=round(r2_score(yte, pipe.predict(Xte)), 4))
    print(name, res[name])

best = max(res, key=lambda k: res[k]["r2"])
print("BEST:", best)
joblib.dump(models[best], "car_price_model.joblib")
json.dump(dict(results=res, best=best, n_clean=len(df), n_train=len(Xtr), n_test=len(Xte)), open("results.json", "w"), indent=1)

# feature importance for best tree model
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
pipe = models["Gradient Boosting"] if best == "Gradient Boosting" else models["Random Forest"]
names = pipe.named_steps["p"].get_feature_names_out()
imp = pd.Series(pipe.named_steps["m"].feature_importances_, index=[n.split("__")[1] for n in names])
# aggregate one-hot columns back to their parent feature
def parent(n):
    for c in categ:
        if n.startswith(c + "_"): return c
    return n
imp = imp.groupby(parent).sum().sort_values()
imp.to_csv("feature_importance.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.6)); imp.plot.barh(ax=ax, color="#305496")
ax.set_xlabel("Importance"); ax.set_title(f"Feature importance ({best})"); plt.tight_layout(); plt.savefig("feat_imp.png", dpi=160)

p = np.expm1(models[best].predict(Xte)); t = np.expm1(yte)
fig, ax = plt.subplots(figsize=(4.6, 4.2)); ax.scatter(t, p, s=8, alpha=.5, color="#305496")
m = max(t.max(), p.max()); ax.plot([0, m], [0, m], "r--", lw=1)
ax.set_xlabel("Actual price (lakh)"); ax.set_ylabel("Predicted price (lakh)"); ax.set_title("Actual vs predicted (test set)")
plt.tight_layout(); plt.savefig("actual_vs_pred.png", dpi=160)
print(imp.sort_values(ascending=False).round(3).to_dict())
