from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

# NSL-KDD 字段名称
COL_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty_level"
]

DATA_DIR = Path(__file__).resolve().parents[1] / "archive"
CATEGORIES = ["protocol_type", "service", "flag"]


def read_partition(path):
    frame = pd.read_csv(path, header=None)
    if frame.shape[1] != len(COL_NAMES) or frame.isna().any().any():
        raise ValueError(f"{path}: expected 43 populated NSL-KDD columns. Run python -m ids.fetch_data.")
    frame.columns = COL_NAMES
    frame = frame.drop(columns="difficulty_level")
    frame["label"] = frame["label"].ne("normal").astype("int8")
    return frame


def transform_partition(frame, scaler, encoders):
    X = frame.drop(columns="label").copy()
    for col in CATEGORIES:
        encoder = encoders[col]
        if isinstance(encoder, OrdinalEncoder):
            X[col] = encoder.transform(X[[col]]).ravel()
        else:
            # Compatibility with LabelEncoder instances in existing saved models.
            X[col] = X[col].map(dict(zip(encoder.classes_, range(len(encoder.classes_))))).fillna(-1)
    return pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)


def load_splits(data_dir=DATA_DIR, train_fraction=1.0, seed=42):
    if not 0 < train_fraction <= 1:
        raise ValueError("train_fraction must be in (0, 1]")
    train = read_partition(Path(data_dir) / "KDDTrain+.txt")
    test = read_partition(Path(data_dir) / "KDDTest+.txt")
    if train_fraction < 1:
        train, _ = train_test_split(train, train_size=train_fraction, stratify=train["label"], random_state=seed)
    features = train.drop(columns="label").copy()
    encoders = {}
    for col in CATEGORIES:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        features[col] = encoder.fit_transform(features[[col]]).ravel()
        encoders[col] = encoder
    scaler = MinMaxScaler().fit(features)
    return (transform_partition(train, scaler, encoders), transform_partition(test, scaler, encoders),
            train["label"], test["label"], scaler, encoders)


if __name__ == "__main__":
    x_train, x_test, *_ = load_splits()
    print(f"KDDTrain+: {len(x_train)} rows. KDDTest+: {len(x_test)} rows.")
