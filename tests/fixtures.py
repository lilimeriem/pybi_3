"""Temporary datasets for AUTOMATED TESTS ONLY. Never imported by the application."""
import numpy as np, pandas as pd

def make_retail(seed=42):
    rng = np.random.default_rng(seed); n = 800
    qty = rng.integers(1, 20, n).astype(float); price = rng.uniform(5, 200, n).round(2); disc = rng.choice([0, .05, .1, .2], n)
    cost = (price * rng.uniform(.5, .8, n)).round(2); rev = (qty * price * (1 - disc)).round(2)
    df = pd.DataFrame({"Order ID": range(1000, 1000 + n), "Order Date": pd.Series(pd.date_range("2024-01-01", periods=n, freq="10h").strftime("%Y-%m-%d")),
        "Product": rng.choice(["Laptop", "Phone", "Desk", "Chair", "Lamp"], n), "Category": rng.choice(["Electronics", "Furniture"], n),
        "Region": rng.choice(["North", "South", "East", "West"], n), "Quantity": qty, "Unit Price": price, "Discount": disc, "Cost": cost,
        "Revenue": rev, "Profit": (rev - qty * cost).round(2)})
    df.loc[rng.choice(n, 40, replace=False), "Quantity"] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "Region"] = np.nan
    df.loc[[5, 90, 300], "Quantity"] = -3
    df.loc[[10, 11, 12], "Category"] = ["electronics", " Electronics ", "FURNITURE"]
    df.loc[[20, 21], "Order Date"] = ["2024-13-45", "not a date"]
    return pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)

def make_students(seed=42):
    rng = np.random.default_rng(seed); n = 600
    sh = rng.normal(12, 4, n).clip(0, 24); att = rng.normal(90, 6, n).clip(60, 100); sc = lambda b: (b + 2 * sh + rng.normal(0, 8, n)).round(1)
    df = pd.DataFrame({"Student ID": range(1, n + 1), "Gender": rng.choice(["F", "M"], n), "Class": rng.choice(["A", "B", "C"], n),
        "Study Hours Per Week": sh.round(1), "Attendance %": att.round(1), "Math Score": sc(35), "Science Score": sc(35), "English Score": sc(38),
        "Parent Education": rng.choice(["High School", "Bachelor", "Master"], n), "Scholarship": rng.choice(["Yes", "No"], n, p=[.3, .7])})
    df["Final Grade"] = ((df["Math Score"] + df["Science Score"] + df["English Score"]) / 3).round(1)
    df["Passed"] = np.where(df["Final Grade"] >= 55, "Yes", "No")
    df.loc[rng.choice(n, 30, replace=False), "Math Score"] = np.nan; df.loc[7, "Attendance %"] = 250
    return df

def make_sensors(seed=42):
    rng = np.random.default_rng(seed); n = 1000; t = np.arange(n)
    df = pd.DataFrame({"Timestamp": pd.date_range("2024-03-01", periods=n, freq="h"), "Machine": rng.choice(["M1", "M2", "M3"], n),
        "Temperature (C)": (60 + 8 * np.sin(t / 50) + rng.normal(0, 1.5, n)).round(2), "Pressure (bar)": rng.normal(5, .4, n).round(3),
        "Vibration (mm/s)": np.abs(rng.normal(2, .5, n)).round(3), "Humidity (%)": rng.uniform(30, 70, n).round(1),
        "Status": rng.choice(["OK", "WARN", "FAIL"], n, p=[.9, .08, .02])})
    df.loc[rng.choice(n, 5, replace=False), "Vibration (mm/s)"] = 15
    df.loc[rng.choice(n, 50, replace=False), "Temperature (C)"] = np.nan
    return df

def make_air_quality(seed=1):
    """Mimics a file that uses -200 as a 'missing' code and ends with empty rows."""
    rng = np.random.default_rng(seed); n = 400
    df = pd.DataFrame({"CO": rng.normal(2, .5, n).round(2), "NOx": rng.normal(150, 30, n).round(1), "T": rng.normal(15, 5, n).round(1)})
    df.loc[rng.choice(n, 30, replace=False), ["CO", "NOx"]] = -200
    return pd.concat([df, pd.DataFrame({c: [np.nan] * 20 for c in df.columns})], ignore_index=True)

def to_csv_bytes(df, sep=","): return df.to_csv(index=False, sep=sep).encode("utf-8")
def to_xlsx_bytes(df, extra_sheet=True):
    import io
    b = io.BytesIO()
    with pd.ExcelWriter(b) as w:
        df.to_excel(w, sheet_name="Students", index=False)
        if extra_sheet: pd.DataFrame({"Note": ["x"]}).to_excel(w, sheet_name="Notes", index=False)
    return b.getvalue()


def make_uci_like(seed=3, n=300, blank=25):
    """Mimics a semicolon CSV with decimal commas, dd/mm/yyyy dates, '19.00.00' times, -200 codes, empty trailing rows and 'Unnamed' columns."""
    rng = np.random.default_rng(seed); d = pd.date_range("2004-03-10", periods=n, freq="h")
    co = rng.normal(2.1, .6, n).round(1); t = rng.normal(15, 5, n).round(1)
    co[rng.choice(n, 20, replace=False)] = -200
    df = pd.DataFrame({"Date": d.strftime("%d/%m/%Y"), "Time": d.strftime("%H.%M.%S"), "CO(GT)": co, "T": t})
    blanks = pd.DataFrame({c: [np.nan] * blank for c in df.columns})
    out = pd.concat([df, blanks], ignore_index=True); out["Unnamed: 4"] = np.nan; out["Unnamed: 5"] = np.nan
    return out

def uci_like_csv_bytes(**kw):
    # Retain the two intentionally empty export columns. Serializing them as
    # ordinary columns avoids injecting malformed blank records between rows.
    return make_uci_like(**kw).to_csv(index=False, sep=";", decimal=",", na_rep="").encode("utf-8")
