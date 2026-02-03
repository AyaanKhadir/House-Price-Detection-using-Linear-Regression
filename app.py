import tempfile

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NEIGHBORHOODS = ["Downtown", "Suburb", "Riverside", "Uptown"]
REQUIRED_COLUMNS = [
    "sqft",
    "bedrooms",
    "bathrooms",
    "age",
    "distance_to_city",
    "neighborhood",
]


def generate_dataset(n_samples: int, noise_level: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            "sqft": rng.integers(600, 3500, size=n_samples),
            "bedrooms": rng.integers(1, 6, size=n_samples),
            "bathrooms": rng.integers(1, 4, size=n_samples),
            "age": rng.integers(0, 60, size=n_samples),
            "distance_to_city": rng.uniform(1.0, 30.0, size=n_samples).round(2),
            "neighborhood": rng.choice(NEIGHBORHOODS, size=n_samples),
        }
    )

    neighborhood_effect = {
        "Downtown": 45,
        "Suburb": 20,
        "Riverside": 28,
        "Uptown": 38,
    }
    baseline = (
        50
        + data["sqft"] * 0.065
        + data["bedrooms"] * 12
        + data["bathrooms"] * 16
        - data["age"] * 0.45
        - data["distance_to_city"] * 1.2
    )
    location_bonus = data["neighborhood"].map(neighborhood_effect)
    noise = rng.normal(0, noise_level, size=n_samples)
    data["price_k"] = (baseline + location_bonus + noise).round(2)
    return data


def build_model(alpha: float) -> Pipeline:
    numeric_features = ["sqft", "bedrooms", "bathrooms", "age", "distance_to_city"]
    categorical_features = ["neighborhood"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Ridge(alpha=alpha)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", model),
        ]
    )


def train_model(n_samples: int, noise_level: float, seed: int, alpha: float):
    data = generate_dataset(n_samples, noise_level, seed)
    train_df, test_df = train_test_split(data, test_size=0.2, random_state=seed)

    model = build_model(alpha)
    model.fit(train_df[REQUIRED_COLUMNS], train_df["price_k"])

    predictions = model.predict(test_df[REQUIRED_COLUMNS])
    mae = mean_absolute_error(test_df["price_k"], predictions)
    r2 = r2_score(test_df["price_k"], predictions)

    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    cv_mae = -cross_val_score(
        model,
        train_df[REQUIRED_COLUMNS],
        train_df["price_k"],
        cv=cv,
        scoring="neg_mean_absolute_error",
    )
    cv_r2 = cross_val_score(
        model,
        train_df[REQUIRED_COLUMNS],
        train_df["price_k"],
        cv=cv,
        scoring="r2",
    )

    residuals = train_df["price_k"] - model.predict(train_df[REQUIRED_COLUMNS])
    residual_std = residuals.std()

    metrics = {
        "mae": mae,
        "r2": r2,
        "cv_mae_mean": cv_mae.mean(),
        "cv_mae_std": cv_mae.std(),
        "cv_r2_mean": cv_r2.mean(),
        "cv_r2_std": cv_r2.std(),
    }

    return {
        "model": model,
        "metrics": metrics,
        "data": data,
        "test_df": test_df.assign(prediction=predictions),
        "residual_std": residual_std,
    }


def format_price(value: float) -> str:
    return f"${value:,.2f}k"


def render_metrics(metrics: dict) -> str:
    return (
        "### Model Health\n"
        f"- Test MAE: **{metrics['mae']:.2f}k**\n"
        f"- Test R²: **{metrics['r2']:.3f}**\n"
        "- Cross-validation (5-fold):\n"
        f"  - MAE: **{metrics['cv_mae_mean']:.2f} ± {metrics['cv_mae_std']:.2f}k**\n"
        f"  - R²: **{metrics['cv_r2_mean']:.3f} ± {metrics['cv_r2_std']:.3f}**"
    )


def make_prediction_plot(test_df: pd.DataFrame):
    fig = px.scatter(
        test_df,
        x="price_k",
        y="prediction",
        labels={"price_k": "Actual price (k$)", "prediction": "Predicted price (k$)"},
        title="Actual vs Predicted Prices",
        trendline="ols",
    )
    fig.update_layout(height=420)
    return fig


def extract_coefficients(model: Pipeline) -> pd.DataFrame:
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = model.named_steps["regressor"].coef_
    coef_df = (
        pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
        .sort_values("coefficient", key=np.abs, ascending=False)
        .reset_index(drop=True)
    )
    return coef_df


def refresh_model(n_samples: int, noise_level: float, seed: int, alpha: float):
    state = train_model(n_samples, noise_level, seed, alpha)
    metrics_md = render_metrics(state["metrics"])
    plot = make_prediction_plot(state["test_df"])
    coef_df = extract_coefficients(state["model"])
    sample_df = state["data"].head(10)
    return state, metrics_md, plot, coef_df, sample_df, gr.update(choices=NEIGHBORHOODS)


def predict_single(
    state: dict,
    sqft: float,
    bedrooms: int,
    bathrooms: int,
    age: int,
    distance_to_city: float,
    neighborhood: str,
):
    payload = pd.DataFrame(
        [
            {
                "sqft": sqft,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "age": age,
                "distance_to_city": distance_to_city,
                "neighborhood": neighborhood,
            }
        ]
    )
    prediction = state["model"].predict(payload)[0]
    interval = 1.96 * state["residual_std"]
    low = prediction - interval
    high = prediction + interval
    return (
        format_price(prediction),
        f"{format_price(low)} to {format_price(high)} (95% interval)",
    )


def batch_predict(state: dict, file_obj):
    if file_obj is None:
        return "Upload a CSV file to get predictions.", pd.DataFrame()

    data = pd.read_csv(file_obj.name)
    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        return f"Missing required columns: {', '.join(missing)}", pd.DataFrame()

    predictions = state["model"].predict(data[REQUIRED_COLUMNS])
    interval = 1.96 * state["residual_std"]
    result = data.copy()
    result["prediction_k"] = predictions.round(2)
    result["prediction_low_k"] = (predictions - interval).round(2)
    result["prediction_high_k"] = (predictions + interval).round(2)
    return "Batch predictions completed.", result


def export_sample_csv(state: dict):
    sample = state["data"][REQUIRED_COLUMNS].head(25)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    sample.to_csv(tmp.name, index=False)
    return tmp.name


def build_interface():
    with gr.Blocks(title="House Price Predictor") as demo:
        gr.Markdown(
            """
            # House Price Predictor (Linear Regression Pro)
            Train a modernized linear model with multiple features, uncertainty bands, and
            batch inference support.
            """
        )

        state = gr.State()

        with gr.Accordion("Training configuration", open=False):
            n_samples = gr.Slider(200, 3000, value=1200, step=100, label="Training samples")
            noise_level = gr.Slider(1.0, 20.0, value=6.0, step=0.5, label="Noise level")
            seed = gr.Slider(1, 9999, value=42, step=1, label="Random seed")
            alpha = gr.Slider(0.1, 20.0, value=1.5, step=0.1, label="Ridge regularization (alpha)")
            train_button = gr.Button("Retrain model")

        metrics_md = gr.Markdown()
        plot = gr.Plot()
        coef_df = gr.Dataframe(headers=["feature", "coefficient"], interactive=False)
        sample_df = gr.Dataframe(interactive=False)

        with gr.Tabs():
            with gr.Tab("Single Prediction"):
                sqft = gr.Number(value=1500, label="House size (sqft)")
                bedrooms = gr.Slider(1, 6, value=3, step=1, label="Bedrooms")
                bathrooms = gr.Slider(1, 4, value=2, step=1, label="Bathrooms")
                age = gr.Slider(0, 60, value=10, step=1, label="Home age (years)")
                distance_to_city = gr.Slider(1.0, 30.0, value=8.0, step=0.5, label="Distance to city (miles)")
                neighborhood = gr.Dropdown(choices=NEIGHBORHOODS, value=NEIGHBORHOODS[0], label="Neighborhood")
                predict_btn = gr.Button("Predict price")
                prediction_out = gr.Textbox(label="Predicted price")
                interval_out = gr.Textbox(label="Uncertainty interval")

            with gr.Tab("Batch Prediction"):
                gr.Markdown(
                    "Upload a CSV file with columns: sqft, bedrooms, bathrooms, age, "
                    "distance_to_city, neighborhood."
                )
                file_input = gr.File(file_types=[".csv"])
                batch_status = gr.Markdown()
                batch_output = gr.Dataframe()
                sample_button = gr.Button("Download sample CSV")
                sample_file = gr.File(label="Sample CSV")

            with gr.Tab("Model Insights"):
                gr.Markdown("Feature coefficients from the latest training run.")

        train_button.click(
            refresh_model,
            inputs=[n_samples, noise_level, seed, alpha],
            outputs=[state, metrics_md, plot, coef_df, sample_df, neighborhood],
        )

        demo.load(
            refresh_model,
            inputs=[n_samples, noise_level, seed, alpha],
            outputs=[state, metrics_md, plot, coef_df, sample_df, neighborhood],
        )

        predict_btn.click(
            predict_single,
            inputs=[state, sqft, bedrooms, bathrooms, age, distance_to_city, neighborhood],
            outputs=[prediction_out, interval_out],
        )

        file_input.change(
            batch_predict,
            inputs=[state, file_input],
            outputs=[batch_status, batch_output],
        )

        sample_button.click(
            export_sample_csv,
            inputs=[state],
            outputs=[sample_file],
        )

        gr.Markdown(
            """
            **What’s new**
            - Ridge-regularized linear regression to reduce overfitting.
            - Cross-validation and model diagnostics.
            - Uncertainty intervals for predictions.
            - Batch inference with CSV uploads.
            """
        )

    return demo


def main():
    demo = build_interface()
    demo.launch(share=True)


if __name__ == "__main__":
    main()
