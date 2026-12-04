from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ml.feature_engineering import NUM_FEATURES, CAT_FEATURES


def make_pipeline(model) -> Pipeline:
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])
    return Pipeline([("pre", pre), ("model", model)])
