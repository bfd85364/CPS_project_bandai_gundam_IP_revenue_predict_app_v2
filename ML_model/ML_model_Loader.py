import joblib
import pandas as pd


def load_and_inspect_model(model_path: str):
    """저장된 LinearRegression(.joblib) 모델을 불러오고 피처 및 파라미터를 확인합니다."""
    model = joblib.load(model_path)

    feature_name = (
        model.feature_names_in_[0]
        if hasattr(model, "feature_names_in_")
        else "input_feature"
    )
    print(f"[{model_path}]")
    print(f"  - 모델 타입: {type(model).__name__}")
    print(f"  - 입력 피처 수(n_features_in_): {getattr(model, 'n_features_in_', 'N/A')}")
    print(f"  - 기대하는 피처명(feature_names_in_): {feature_name}")
    print(f"  - 기울기(coef_): {model.coef_}")
    print(f"  - 절편(intercept_): {model.intercept_}")
    return model, feature_name


def predict_single_feature(model, feature_name: str, values: list[float]) -> pd.DataFrame:
    """모델의 feature_names_in_에 맞춘 DataFrame으로 예측값을 반환합니다."""
    X_new = pd.DataFrame({feature_name: values})
    preds = model.predict(X_new)
    result_df = X_new.copy()
    result_df["predicted_value"] = preds
    return result_df



if __name__ == "__main__":
    model_path = r"C:\Users\User\source\repos\gundam_ip_prediction_aplication\ML_model" #실제 머신러닝 모델 파일이 저장된 폴더 경로
    model, feat_col = load_and_inspect_model(model_path)

    # 예: feature_name이 'Half_2nd' 또는 '1st_half' 또는 'Full_Year' 또는 'years' (연도)인 경우
    sample_inputs = [100.0, 120.0, 150.0]
    df_pred = predict_single_feature(model, feat_col, sample_inputs)
    print(df_pred)
