# import pandas as pd

# def load_and_preprocess_data(path):
#     df = pd.read_csv(path)
#     df = df.dropna(subset=["TenYearCHD"])
#     df.fillna(df.median(), inplace=True)

#     features = [
#         "age","education","currentSmoker","cigsPerDay","BPMeds",
#         "prevalentStroke","prevalentHyp","diabetes","totChol",
#         "sysBP","diaBP","BMI","heartRate","glucose"
#     ]

#     return df[features], df["TenYearCHD"]


import pandas as pd

def load_and_preprocess_data(path):
    df = pd.read_csv(path)

    df = df.dropna(subset=["TenYearCHD"])
    df.fillna(df.median(), inplace=True)

    features = [
        "age", "education", "currentSmoker", "cigsPerDay",
        "BPMeds", "prevalentStroke", "prevalentHyp",
        "diabetes", "totChol", "sysBP", "diaBP",
        "BMI", "heartRate", "glucose"
    ]

    X = df[features]
    y = df["TenYearCHD"]

    return X, y
