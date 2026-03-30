import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_and_preprocessing(
        csv_path: str,
        preprocess: bool = True
) -> tuple[dict[int, str], np.ndarray, np.ndarray]:
    data = pd.read_csv(csv_path)

    # Renaming the columns by removing leading whitespace
    col_names = {col: col.strip() for col in data.columns}
    data.rename(columns=col_names, inplace=True)

    # Remove duplicates
    data.drop_duplicates(inplace=True)

    # Remove missing values
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    data.dropna(inplace=True)

    # Convert categorical label to numerical label
    le = LabelEncoder()
    data['Label'] = le.fit_transform(data['Label'])

    id2label = {i: le.classes_[i] for i in range(len(le.classes_))}

    if not preprocess:
        X = data.drop('Label', axis=1).values.copy()
        y = data['Label'].values.copy().reshape(-1, 1)
        return id2label, X, y

    # Reduce memory usage
    for col in data.columns:
        col_type = data[col].dtype
        if col_type != object:
            c_min = data[col].min()
            c_max = data[col].max()

            if (
                    str(col_type).find('float') >= 0
                    and c_min > np.finfo(np.float32).min
                    and c_max < np.finfo(np.float32).max
            ):
                data[col] = data[col].astype(np.float32)

            elif str(col_type).find('int') >= 0 and c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                data[col] = data[col].astype(np.int32)

    # Dropping columns with only one unique value
    num_unique = data.nunique()
    not_one_variable = num_unique[num_unique > 1].index
    data = data[not_one_variable]

    # Remove Outliers: Pending

    # Normalization: Pending

    X = data.drop('Label', axis=1).values.copy()
    y = data['Label'].values.copy().reshape(-1, 1)

    return id2label, X, y
