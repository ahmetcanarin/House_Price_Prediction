import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import warnings

# Configure pandas display options to make EDA outputs easier to inspect.
pd.set_option("display.max_columns", None)
pd.set_option("display.expand_frame_repr", False)
pd.set_option("display.max_rows", None)
pd.set_option("display.float_format", lambda x: "%.2f" % x)

warnings.simplefilter(action="ignore", category=Warning)

# =========================
# 1. DATA INGESTION
# =========================
# The competition provides separate train and test files.
# We concatenate them before preprocessing so that:
# - missing value handling is applied consistently,
# - category levels stay aligned across train and test,
# - one-hot encoding produces the same feature space for both sets.
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

df = pd.concat([train_df, test_df], ignore_index=True)

# Quick sanity checks
train_df.head()
test_df.head()
df.head()


# =========================
# 2. EDA HELPERS
# =========================
def check_df(dataframe, head=5):
    """Display a compact general overview of the dataset."""
    print("##################### Shape #####################")
    print(dataframe.shape)
    print("##################### Types #####################")
    print(dataframe.dtypes)
    print("##################### Head #####################")
    print(dataframe.head(head))
    print("##################### Tail #####################")
    print(dataframe.tail(head))
    print("##################### NA #####################")
    print(dataframe.isnull().sum())
    print("##################### Quantiles #####################")
    print(dataframe.describe([0.05, 0.50, 0.95, 0.99]).T)


def grab_col_names(dataframe, cat_th=10, car_th=20):
    """
    Return column groups used during preprocessing.

    cat_cols     : categorical columns
    num_cols     : numerical columns
    cat_but_car  : high-cardinality categorical columns
    num_but_cat  : numeric columns that behave like categories
    """
    cat_cols = [col for col in dataframe.columns
                if str(dataframe[col].dtypes) in ["category", "object", "bool"]]

    num_but_cat = [col for col in dataframe.columns
                   if dataframe[col].nunique() < cat_th and dataframe[col].dtypes in [int, float]]

    cat_but_car = [col for col in dataframe.columns
                   if dataframe[col].nunique() > car_th and str(dataframe[col].dtypes) in ["category", "object"]]

    cat_cols = cat_cols + num_but_cat
    cat_cols = [col for col in cat_cols if col not in cat_but_car]

    num_cols = [col for col in dataframe.columns if dataframe[col].dtypes in [int, float]]
    num_cols = [col for col in num_cols if col not in cat_cols]

    # PoolArea is numeric even though it may look categorical because many values are zero.
    if "PoolArea" in cat_cols:
        cat_cols.remove("PoolArea")
    if "PoolArea" not in num_cols:
        num_cols.append("PoolArea")

    print(f"Observations: {dataframe.shape[0]}")
    print(f"Variables: {dataframe.shape[1]}")
    print(f"cat_cols: {len(cat_cols)}")
    print(f"num_cols: {len(num_cols)}")
    print(f"cat_but_car: {len(cat_but_car)}")
    print(f"num_but_cat: {len(num_but_cat)}")

    return cat_cols, num_cols, cat_but_car


def cat_summary(dataframe, col_name):
    """Show count and ratio distribution for a categorical variable."""
    print(pd.DataFrame({
        col_name: dataframe[col_name].value_counts(),
        "Ratio": 100 * dataframe[col_name].value_counts() / len(dataframe)
    }))
    print("##########################################")


def num_summary(dataframe, numerical_col, plot=False):
    """Show quantiles for a numerical feature and optionally its histogram."""
    quantiles = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
    print(dataframe[numerical_col].describe(quantiles).T)

    if plot:
        dataframe[numerical_col].hist()
        plt.xlabel(numerical_col)
        plt.title(numerical_col)
        plt.show(block=True)


def target_summary_with_cat(dataframe, target, categorical_col):
    """Compare target mean across category levels."""
    print(pd.DataFrame({"TARGET_MEAN": dataframe.groupby(categorical_col)[target].mean()}), end="\n\n\n")


def outlier_thresholds(dataframe, col_name, q1=0.05, q3=0.95):
    """
    Compute IQR-based outlier limits using wider quantiles.
    This is useful for skewed real-estate variables where classic 25/75 limits
    can be too aggressive.
    """
    quartile1 = dataframe[col_name].quantile(q1)
    quartile3 = dataframe[col_name].quantile(q3)
    interquantile_range = quartile3 - quartile1
    up_limit = quartile3 + 1.5 * interquantile_range
    low_limit = quartile1 - 1.5 * interquantile_range
    return low_limit, up_limit


def check_outlier(dataframe, col_name):
    """Return True if the column contains values outside the defined limits."""
    low_limit, up_limit = outlier_thresholds(dataframe, col_name)
    return dataframe[(dataframe[col_name] > up_limit) | (dataframe[col_name] < low_limit)].any(axis=None)


def missing_values_table(dataframe, na_name=False):
    """Summarize missing values and optionally return the missing columns."""
    na_columns = [col for col in dataframe.columns if dataframe[col].isnull().sum() > 0]

    n_miss = dataframe[na_columns].isnull().sum().sort_values(ascending=False)
    ratio = (dataframe[na_columns].isnull().sum() / dataframe.shape[0] * 100).sort_values(ascending=False)
    missing_df = pd.concat([n_miss, np.round(ratio, 2)], axis=1, keys=["n_miss", "ratio"])
    print(missing_df, end="\n")

    if na_name:
        return na_columns


def missing_vs_target(dataframe, target, na_columns):
    """
    Check whether missingness itself carries predictive signal.
    In housing data, NA often means absence of a feature rather than random omission.
    """
    temp_df = dataframe.copy()

    for col in na_columns:
        temp_df[col + "_NA_FLAG"] = np.where(temp_df[col].isnull(), 1, 0)

    na_flags = temp_df.loc[:, temp_df.columns.str.contains("_NA_")].columns

    for col in na_flags:
        print(pd.DataFrame({
            "TARGET_MEAN": temp_df.groupby(col)[target].mean(),
            "Count": temp_df.groupby(col)[target].count()
        }), end="\n\n\n")


def replace_with_thresholds(dataframe, variable):
    """Cap extreme values instead of dropping rows to preserve training signal."""
    low_limit, up_limit = outlier_thresholds(dataframe, variable)
    dataframe.loc[(dataframe[variable] < low_limit), variable] = low_limit
    dataframe.loc[(dataframe[variable] > up_limit), variable] = up_limit


def rare_analyser(dataframe, target, cat_cols):
    """Inspect rare categories and their relationship with the target."""
    for col in cat_cols:
        print(col, ":", len(dataframe[col].value_counts()))
        print(pd.DataFrame({
            "COUNT": dataframe[col].value_counts(),
            "RATIO": dataframe[col].value_counts() / len(dataframe),
            "TARGET_MEAN": dataframe.groupby(col)[target].mean()
        }), end="\n\n\n")


def rare_encoder(dataframe, rare_perc):
    """
    Consolidate infrequent labels into a single 'Rare' class.
    This reduces noise and stabilizes one-hot encoded feature space.
    """
    temp_df = dataframe.copy()

    rare_columns = [col for col in temp_df.columns if temp_df[col].dtypes == "O"
                    and (temp_df[col].value_counts() / len(temp_df) < rare_perc).any(axis=None)]

    for var in rare_columns:
        tmp = temp_df[var].value_counts() / len(temp_df)
        rare_labels = tmp[tmp < rare_perc].index
        temp_df[var] = np.where(temp_df[var].isin(rare_labels), "Rare", temp_df[var])

    return temp_df


def label_encoder(dataframe, binary_col):
    """Label-encode binary string columns."""
    labelencoder = LabelEncoder()
    dataframe[binary_col] = labelencoder.fit_transform(dataframe[binary_col])
    return dataframe


def one_hot_encoder(dataframe, categorical_cols, drop_first=True):
    """Apply one-hot encoding to remaining nominal categorical variables."""
    dataframe = pd.get_dummies(dataframe, columns=categorical_cols, drop_first=drop_first)
    return dataframe


def plot_importance(model, features, num=None, save=False):
    """Visualize model-based feature importances."""
    if num is None:
        num = len(features.columns)

    feature_imp = pd.DataFrame({
        "Value": model.feature_importances_,
        "Feature": features.columns
    })

    plt.figure(figsize=(10, 10))
    sns.set(font_scale=1)
    sns.barplot(
        x="Value",
        y="Feature",
        data=feature_imp.sort_values(by="Value", ascending=False).head(num)
    )
    plt.title("Feature Importance")
    plt.tight_layout()

    if save:
        plt.savefig("importances.png")

    plt.show()


# =========================
# 3. INITIAL EXPLORATION
# =========================
check_df(df)

df["Id"].nunique()
df.shape

cat_cols, num_cols, cat_but_car = grab_col_names(df, 15)

# Some integer-coded variables are actually categorical time / class descriptors.
# Converting them to string prevents the model from treating them as ordered numeric values.
df["MSSubClass"] = df["MSSubClass"].astype(str)
df["MoSold"] = df["MoSold"].astype(str)
df["YrSold"] = df["YrSold"].astype(str)

cat_cols, num_cols, cat_but_car = grab_col_names(df, 15)

# Distribution analysis
for col in cat_cols:
    cat_summary(df, col)

for col in num_cols:
    num_summary(df, col)

# Category-level target relationship
for col in cat_cols:
    target_summary_with_cat(df, "SalePrice", col)

# Outlier scan across numeric predictors
for col in num_cols:
    print(col, ":", check_outlier(df, col))

# Missing value diagnostics
missing_values_table(df)

msno.bar(df[cat_cols])
plt.show()

msno.bar(df[num_cols])
plt.show()

msno.matrix(df[cat_cols])
plt.show()

msno.matrix(df[num_cols])
plt.show()

msno.heatmap(df[cat_cols])
plt.show()

msno.heatmap(df[num_cols])
plt.show()

na_cols = missing_values_table(df, True)
missing_vs_target(df, "SalePrice", na_cols)


# =========================
# 4. FEATURE ENGINEERING
# =========================

# 4.1 Outlier treatment
for col in num_cols:
    if check_outlier(df, col):
        replace_with_thresholds(df, col)

for col in num_cols:
    print(col, ":", check_outlier(df, col))

# 4.2 Missing value handling
# For many housing attributes, NA means the feature does not exist.
none_in_cat = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "GarageType",
    "GarageFinish", "GarageQual", "GarageCond", "BsmtQual", "BsmtCond",
    "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "MasVnrType"
]

for col in none_in_cat:
    df[col].fillna("None", inplace=True)

# Numerical housing components where NA is interpreted as 0 / absent.
zero_cols = [
    "GarageYrBlt", "GarageArea", "GarageCars", "BsmtFinSF1", "BsmtFinSF2",
    "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"
]

for col in zero_cols:
    df[col].fillna(0, inplace=True)

# LotFrontage is neighborhood-sensitive, so imputing by neighborhood median is more realistic
# than global median imputation.
df["LotFrontage"].fillna(df.groupby("Neighborhood")["LotFrontage"].transform("median"), inplace=True)

# Remaining missing values are imputed with mode as a practical fallback.
na_cols_remain = [col for col in df.columns if df[col].isnull().sum() > 0 and col != "SalePrice"]

for col in na_cols_remain:
    df[col].fillna(df[col].mode()[0], inplace=True)

[col for col in df.columns if df[col].isnull().sum() > 0]

# 4.3 Rare encoding
rare_analyser(df, "SalePrice", cat_cols)
new_df = rare_encoder(df, 0.06)
rare_analyser(new_df, "SalePrice", cat_cols)

# Note: the rare-encoded frame is inspected for analysis, but the downstream pipeline
# continues with df rather than new_df.

# 4.4 Domain-driven feature creation
df["YrSold"] = df["YrSold"].astype(int)

df["NEW_HouseAge"] = df["YrSold"] - df["YearBuilt"]
df.loc[df["NEW_HouseAge"] < 0, "NEW_HouseAge"] = 0

df["NEW_YearsSinceRemod"] = df["YrSold"] - df["YearRemodAdd"]
df.loc[df["NEW_YearsSinceRemod"] < 0, "NEW_YearsSinceRemod"] = 0

df["NEW_IsNewHouse"] = (df["YearBuilt"] == df["YrSold"]).astype(int)

# Combine area-related variables to capture usable living / auxiliary space more holistically.
df["NEW_TotalSqFeet"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
df["NEW_TotalBath"] = df["FullBath"] + (0.5 * df["HalfBath"]) + df["BsmtFullBath"] + (0.5 * df["BsmtHalfBath"])
df["NEW_TotalPorchSqFeet"] = (
    df["OpenPorchSF"] + df["3SsnPorch"] + df["EnclosedPorch"] + df["ScreenPorch"] + df["WoodDeckSF"]
)

# Binary existence flags often help tree-based models exploit sparse structural attributes.
df["NEW_HasGarage"] = (df["GarageArea"] > 0).astype(int)
df["NEW_Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
df["NEW_HasPool"] = (df["PoolArea"] > 0).astype(int)
df["NEW_HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)
df["NEW_HasFireplace"] = (df["Fireplaces"] > 0).astype(int)

cat_cols, num_cols, cat_but_car = grab_col_names(df, 15)

for col in cat_cols:
    target_summary_with_cat(df, "SalePrice", col)

# 4.5 Encoding
binary_cols = [col for col in df.columns if df[col].dtype not in [int, float] and df[col].nunique() == 2]

# CentralAir is manually encoded for clarity before generic binary encoding.
df["CentralAir"] = df["CentralAir"].apply(lambda x: 1 if x == "Y" else 0)

for col in binary_cols:
    label_encoder(df, col)

cat_cols, num_cols, cat_but_car = grab_col_names(df, 15)

# Ordinal mappings preserve rank information for quality-related features.
quality = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
quality_cols = [col for col in df.columns if df[col].isin(quality.keys()).all()]

for col in quality_cols:
    df[col] = df[col].map(quality)

exposure_map = {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0}
df["BsmtExposure"] = df["BsmtExposure"].map(exposure_map)

bsmt_fin_map = {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0}
fin_cols = [col for col in df.columns if df[col].isin(bsmt_fin_map.keys()).all()]

for col in fin_cols:
    df[col] = df[col].map(bsmt_fin_map)

garage_finish_map = {"Fin": 3, "RFn": 2, "Unf": 1, "None": 0}
df["GarageFinish"] = df["GarageFinish"].map(garage_finish_map)

functional_map = {"Typ": 7, "Min1": 6, "Min2": 5, "Mod": 4, "Maj1": 3, "Maj2": 2, "Sev": 1, "Sal": 0}
df["Functional"] = df["Functional"].map(functional_map)

cat_cols, num_cols, cat_but_car = grab_col_names(df, 15)

# Drop columns that are uninformative or dominated by a single placeholder value.
zero_cols = [col for col in df.columns if (df[col] == 0).all(axis=None)]

drop_list = [
    col for col in df.columns
    if (df[col] == "None").any() and (df[col].value_counts()["None"] / df.shape[0] * 100 > 80)
]

df.drop(drop_list, axis=1, inplace=True)
df.drop(zero_cols, axis=1, inplace=True)

# Apply one-hot encoding only to remaining nominal object columns.
object_cols = [col for col in df.columns if str(df[col].dtypes) == "object"]
df = one_hot_encoder(df, object_cols)

# Convert boolean dummies to int to avoid downstream estimator inconsistencies.
for col in df.columns:
    if df[col].dtypes == "bool":
        df[col] = df[col].astype(int)

df.head(10)
df.info()
df.shape


# =========================
# 5. MODELING
# =========================

# Rows with known SalePrice belong to the training set.
# Rows with missing SalePrice correspond to the competition test set.
df_train = df[df["SalePrice"].notnull()]
df_test = df[df["SalePrice"].isnull()]

X = df_train.drop(columns=["SalePrice", "Id"], axis=1)
y = df_train["SalePrice"]

# Benchmark multiple algorithms before investing in tuning.
models = [
    ("LR", LinearRegression()),
    ("CART", DecisionTreeRegressor()),
    ("RF", RandomForestRegressor()),
    ("GBM", GradientBoostingRegressor()),
    ("XGBoost", XGBRegressor(objective="reg:squarederror")),
    ("LightGBM", LGBMRegressor()),
    ("CatBoost", CatBoostRegressor(verbose=False))
]

for name, regressor in models:
    rmse = np.mean(np.sqrt(-cross_val_score(regressor, X, y, cv=5, scoring="neg_mean_squared_error")))
    print(f"RMSE: {round(rmse, 4)} ({name})")

# Target statistics help contextualize the RMSE scale.
df["SalePrice"].mean()
df["SalePrice"].std()

# CatBoost achieved the strongest baseline result, so it becomes the main tuning candidate.
catboost = CatBoostRegressor(random_seed=42, verbose=False).fit(X, y)
print("Model trained.")

rmse = np.mean(np.sqrt(-cross_val_score(catboost, X, y, cv=5, scoring="neg_mean_squared_error")))
print("Cross-validated RMSE calculated.")

params = {
    "iterations": [200, 500],
    "learning_rate": [0.01, 0.05, 0.1],
    "depth": [4, 6, 8],
    "l2_leaf_reg": [1, 5]
}

catboost_gs = GridSearchCV(
    catboost,
    params,
    cv=3,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
    verbose=1
)

print("Hyperparameter optimization initialized. This may take a while...")
catboost_gs.fit(X, y)
print("Optimization completed.")

catboost_gs.best_estimator_

# =========================
# 6. MODEL INTERPRETATION
# =========================
model = CatBoostRegressor(random_seed=42, verbose=False)
model.fit(X, y)

plot_importance(model, X)

# =========================
# 7. COMPETITION SUBMISSION
# =========================
# Train final model on full training data and score the holdout competition test set.
model = CatBoostRegressor(random_seed=42, verbose=False)
model.fit(X, y)
print("Final model trained.")

predictions = model.predict(df_test.drop(["Id", "SalePrice"], axis=1))

Submission = pd.DataFrame({
    "Id": df_test["Id"],
    "SalePrice": predictions
})

Submission.head(30)
