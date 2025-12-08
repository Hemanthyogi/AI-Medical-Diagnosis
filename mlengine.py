import pandas as pd
import numpy as np
import threading
import networkx as nx

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction import FeatureHasher
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import RandomOverSampler

class MLEngine:
    def __init__(self, df: pd.DataFrame, target_col="disease"):
        self.lock = threading.Lock()
        self.df_raw = df.copy()

        # Auto-detect target column
        cols_lower = {c.lower(): c for c in df.columns}
        if target_col.lower() in cols_lower:
            self.target_col = cols_lower[target_col.lower()]
        elif "diseases" in cols_lower:
            self.target_col = cols_lower["diseases"]
        elif "disease" in cols_lower:
            self.target_col = cols_lower["disease"]
        else:
            raise ValueError(f"Target column not found. Available columns: {list(df.columns)}")

        print(f"[INFO] Using target column: {self.target_col}")
        self.prediction_cache = {}
        self._prepare_and_train(self.df_raw)

    # --- Hash function ---
    def _hash_encode(self, series: pd.Series, n_features=5):
        hasher = FeatureHasher(n_features=n_features, input_type="string")
        hashed = hasher.transform(series.astype(str).values.reshape(-1, 1))
        return pd.DataFrame(hashed.toarray(), columns=[f"{series.name}_hash{i}" for i in range(n_features)])

    # --- Encode categoricals safely ---
    def _encode_categoricals(self, df: pd.DataFrame):
        df = df.copy()
        replacements = {
            "M": 1, "F": 0, "Male": 1, "Female": 0,
            "Yes": 1, "No": 0, "True": 1, "False": 0
        }
        df = df.replace(replacements)

        for col in df.columns:
            if col == self.target_col:
                continue
            if np.issubdtype(df[col].dtype, np.number):
                continue
            if df[col].nunique() > 50:
                hashed = self._hash_encode(df[col], n_features=5)
                df = df.drop(columns=[col]).join(hashed)
            else:
                df[col] = df[col].astype("category").cat.codes

        return df

    # --- Prepare features and labels ---
    def _prepare_features_and_labels(self, df: pd.DataFrame):
        df = self._encode_categoricals(df)
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]
        return X, y

    # --- Build bipartite graph ---
    def _build_bipartite_graph(self, df: pd.DataFrame, symptom_cols=None):
        G = nx.Graph()
        if symptom_cols is None:
            symptom_cols = [c for c in df.columns if c != self.target_col]

        diseases = df[self.target_col].unique()
        for d in diseases:
            G.add_node(f"d:{d}", bipartite=1, type="disease")
        for s in symptom_cols:
            G.add_node(f"s:{s}", bipartite=0, type="symptom")

        for _, row in df.iterrows():
            dnode = f"d:{row[self.target_col]}"
            for s in symptom_cols:
                val = row.get(s, 0)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                if isinstance(val, str):
                    val = 1 if val.strip().lower() in ["yes", "true", "1"] else 0
                try:
                    if float(val) > 0:
                        snode = f"s:{s}"
                        if G.has_edge(snode, dnode):
                            G[snode][dnode]["weight"] += 1
                        else:
                            G.add_edge(snode, dnode, weight=1)
                except ValueError:
                    continue
        return G

    # --- Prepare & train ---
    def _prepare_and_train(self, df: pd.DataFrame):
        with self.lock:
            self.df_clean = df.copy()
            self.df_clean[self.target_col] = (
                self.df_clean[self.target_col].astype(str).str.strip().str.title()
            )

            # Remove rare classes
            min_samples = 2
            mask = self.df_clean[self.target_col].map(
                self.df_clean[self.target_col].value_counts()
            ) >= min_samples
            self.df_clean = self.df_clean[mask]

            X, y = self._prepare_features_and_labels(self.df_clean)

            y = y.astype("category")
            self.label_encoder = dict(enumerate(y.cat.categories))
            y_codes = y.cat.codes

            # Balance dataset
            ros = RandomOverSampler(random_state=42)
            X_res, y_res = ros.fit_resample(X, y_codes)

            classes = np.unique(y_res)
            weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_res)
            self.class_weight_dict = dict(zip(classes, weights))

            imputer = SimpleImputer(strategy="most_frequent")
            X_res = pd.DataFrame(imputer.fit_transform(X_res), columns=X_res.columns)
            self.imputer = imputer
            X_res = X_res.astype("float32")
            self.feature_columns = list(X_res.columns)

            # Build graph
            self.bipartite_graph = self._build_bipartite_graph(self.df_clean, symptom_cols=self.feature_columns)
            self.disease_counts = self.df_clean[self.target_col].value_counts().to_dict()

            # Train models
            dt = DecisionTreeClassifier(
                random_state=42, max_depth=6, min_samples_split=10, min_samples_leaf=5,
                class_weight=self.class_weight_dict
            )
            rf = RandomForestClassifier(
                n_estimators=50, max_depth=8, max_features="sqrt",
                class_weight=self.class_weight_dict, random_state=42
            )
            lr = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42))
            ])

            voting = VotingClassifier(estimators=[("dt", dt), ("rf", rf), ("lr", lr)], voting="soft")
            voting.fit(X_res, y_res)
            self.model = voting
            self.model_classes = y.cat.categories

    # --- Graph prediction ---
    def graph_based_prediction(self, input_data):
        scores = {}
        symptom_nodes = [f"s:{k}" for k, v in input_data.items() if v == 1]
        for s in symptom_nodes:
            if self.bipartite_graph.has_node(s):
                for n in self.bipartite_graph.neighbors(s):
                    if n.startswith("d:"):
                        disease = n[2:]
                        weight = self.bipartite_graph[s][n]["weight"]
                        freq = self.disease_counts.get(disease, 1)
                        scores[disease] = scores.get(disease, 0) + (weight / freq)
        if scores:
            return max(scores, key=scores.get)
        return None

    # --- Hybrid prediction with hashed symptoms ---
    def predict(self, input_data: dict):
        with self.lock:
            # Prepare dataframe
            input_df = pd.DataFrame([input_data])

            # Handle high-cardinality columns like 'symptoms'
            for col in input_df.columns:
                if col not in self.feature_columns and isinstance(input_data[col], list):
                    hashed = self._hash_encode(pd.Series([input_data[col]], name=col))
                    for h_col in hashed.columns:
                        if h_col in self.feature_columns:
                            input_df[h_col] = hashed[h_col].iloc[0]
                    input_df = input_df.drop(columns=[col])

            input_df = self._encode_categoricals(input_df)

            # Ensure all columns match training
            for col in self.feature_columns:
                if col not in input_df.columns:
                    input_df[col] = 0
            input_df = input_df[self.feature_columns]
            input_df = pd.DataFrame(self.imputer.transform(input_df), columns=input_df.columns)

            probs = self.model.predict_proba(input_df)[0]
            top_idx = probs.argmax()
            top_prob = probs[top_idx]
            ml_pred_code = self.model.classes_[top_idx]
            ml_pred = self.label_encoder.get(ml_pred_code, str(ml_pred_code))

            # Fallback to graph if ML is uncertain
            if top_prob < 0.7:
                graph_pred = self.graph_based_prediction(input_data)
                if graph_pred:
                    ml_pred = graph_pred

            return ml_pred
