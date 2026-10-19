import numpy as np
import onnxruntime as ort


def main():
    print("Initializing ONNX Runtime...")
    session = ort.InferenceSession("iris_model.onnx")

    input_name = session.get_inputs()[0].name
    print(f"Model input tensor name: {input_name}")

    samples = np.array(
        [
            [5.1, 3.5, 1.4, 0.2],
            [6.2, 3.4, 5.4, 2.3],
        ],
        dtype=np.float32,
    )
    print(f"Input data:\n{samples}")

    predictions = session.run(None, {input_name: samples})
    predicted_classes = predictions[0]
    probabilities = predictions[1]

    print("\nONNX Runtime inference results:")
    print(f"Predicted classes: {predicted_classes}")
    print(f"Class probabilities:\n{probabilities}")


if __name__ == "__main__":
    main()
