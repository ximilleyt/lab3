import mlflow
import mlflow.sklearn
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType


mlflow.set_tracking_uri("http://127.0.0.1:5000")


def main():
    model_uri = "models:/iris_production_model/Staging"
    print(f"Loading model from registry: {model_uri}")

    model = mlflow.sklearn.load_model(model_uri)

    initial_type = [("float_input", FloatTensorType([None, 4]))]
    print("Converting sklearn model to ONNX...")

    onnx_model = to_onnx(model, initial_types=initial_type, target_opset=15)

    output_path = "iris_model.onnx"
    with open(output_path, "wb") as file:
        file.write(onnx_model.SerializeToString())

    print(f"ONNX export finished: {output_path}")


if __name__ == "__main__":
    main()
