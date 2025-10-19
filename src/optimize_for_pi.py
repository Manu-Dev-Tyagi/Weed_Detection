"""
Model optimization script for Raspberry Pi deployment.
This module converts trained models to TensorFlow Lite format for edge deployment.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

from preprocess import create_data_generators, check_dataset_structure

class ModelOptimizer:
    """
    Class to optimize models for Raspberry Pi deployment.
    """

    def __init__(self, model_path, output_dir="../models"):
        """
        Initialize the optimizer.

        Args:
            model_path (str): Path to the trained model file
            output_dir (str): Directory to save optimized models
        """
        self.model_path = model_path
        self.output_dir = output_dir
        self.model = None

        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Load the model
        self.load_model()

    def load_model(self):
        """Load the trained model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        print(f"Loading model from: {self.model_path}")
        self.model = load_model(self.model_path)
        print("✅ Model loaded successfully!")

    def convert_to_tflite(self, optimization_level="default", quantization=False, representative_dataset=None):
        """
        Convert model to TensorFlow Lite format.

        Args:
            optimization_level (str): "default", "size", or "latency"
            quantization (bool): Whether to apply post-training quantization
            representative_dataset: Representative dataset for quantization

        Returns:
            str: Path to the converted TFLite model
        """
        print(f"Converting model to TensorFlow Lite (optimization: {optimization_level})...")

        # Create TFLite converter
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)

        # Set optimization flags
        if optimization_level == "size":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        elif optimization_level == "latency":
            converter.optimizations = [tf.lite.Optimize.OPTIMIZE_FOR_LATENCY]
        elif optimization_level == "default":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

        # Apply quantization if requested
        if quantization:
            print("Applying post-training quantization...")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

            if representative_dataset is not None:
                print("Using representative dataset for quantization...")
                converter.representative_dataset = representative_dataset
                # For full integer quantization (optional)
                # converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                # converter.inference_input_type = tf.int8
                # converter.inference_output_type = tf.int8

        # Convert the model
        try:
            tflite_model = converter.convert()
            print("✅ Model converted successfully!")
        except Exception as e:
            print(f"❌ Conversion failed: {str(e)}")
            return None

        # Save the converted model
        model_name = os.path.splitext(os.path.basename(self.model_path))[0]
        optimization_suffix = f"_{optimization_level}" if optimization_level != "default" else ""
        quantization_suffix = "_quantized" if quantization else ""

        tflite_filename = f"{model_name}{optimization_suffix}{quantization_suffix}.tflite"
        tflite_path = os.path.join(self.output_dir, tflite_filename)

        with open(tflite_path, "wb") as f:
            f.write(tflite_model)

        print(f"TensorFlow Lite model saved to: {tflite_path}")

        # Get model size information
        original_size = os.path.getsize(self.model_path)
        tflite_size = os.path.getsize(tflite_path)
        compression_ratio = original_size / tflite_size

        print(f"Original model size: {original_size / 1024 / 1024:.2f} MB")
        print(f"TFLite model size: {tflite_size / 1024 / 1024:.2f} MB")
        print(f"Compression ratio: {compression_ratio:.2f}x")

        return tflite_path

    def create_representative_dataset(self, dataset_dir, num_samples=100):
        """
        Create a representative dataset for quantization.

        Args:
            dataset_dir (str): Path to dataset directory
            num_samples (int): Number of samples to use

        Returns:
            function: Representative dataset generator
        """
        if not check_dataset_structure(dataset_dir):
            print("Warning: Dataset structure is incorrect, skipping representative dataset")
            return None

        print(f"Creating representative dataset with {num_samples} samples...")

        # Create data generator
        _, val_gen = create_data_generators(dataset_dir, dataset_dir, batch_size=1)

        # Collect representative samples
        representative_data = []
        for i, (batch_x, _) in enumerate(val_gen):
            if i >= num_samples:
                break
            representative_data.append(batch_x)

        def representative_dataset_gen():
            for data in representative_data:
                yield [data.astype(np.float32)]

        return representative_dataset_gen

    def benchmark_tflite_model(self, tflite_path, test_images=None, num_runs=10):
        """
        Benchmark TensorFlow Lite model performance.

        Args:
            tflite_path (str): Path to TFLite model
            test_images (np.array): Test images for benchmarking
            num_runs (int): Number of inference runs for timing

        Returns:
            dict: Benchmark results
        """
        print(f"Benchmarking TensorFlow Lite model: {tflite_path}")

        # Load TFLite model
        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()

        # Get input and output details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        print(f"Input shape: {input_details[0]['shape']}")
        print(f"Input dtype: {input_details[0]['dtype']}")
        print(f"Output shape: {output_details[0]['shape']}")

        # Create dummy input if test images not provided
        if test_images is None:
            input_shape = input_details[0]['shape']
            test_images = np.random.random(input_shape).astype(np.float32)

        # Warm-up run
        interpreter.set_tensor(input_details[0]['index'], test_images)
        interpreter.invoke()

        # Benchmark inference time
        import time
        times = []
        for _ in range(num_runs):
            start_time = time.time()
            interpreter.set_tensor(input_details[0]['index'], test_images)
            interpreter.invoke()
            output_data = interpreter.get_tensor(output_details[0]['index'])
            end_time = time.time()
            times.append(end_time - start_time)

        avg_time = np.mean(times)
        std_time = np.std(times)

        benchmark_results = {
            'average_inference_time_ms': avg_time * 1000,
            'std_inference_time_ms': std_time * 1000,
            'min_inference_time_ms': min(times) * 1000,
            'max_inference_time_ms': max(times) * 1000,
            'fps': 1.0 / avg_time
        }

        print(f"Average inference time: {avg_time * 1000:.2f} ± {std_time * 1000:.2f} ms")
        print(f"Estimated FPS: {1.0 / avg_time:.1f}")

        return benchmark_results

    def create_raspberry_pi_deployment_script(self, tflite_path):
        """
        Create a deployment script for Raspberry Pi.

        Args:
            tflite_path (str): Path to TFLite model
        """
        script_content = f'''#!/usr/bin/env python3
"""
Raspberry Pi deployment script for weed detection.
This script runs the optimized TensorFlow Lite model on Raspberry Pi.
"""

import time
import numpy as np
import cv2
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow.lite as tflite

class RaspberryPiWeedDetector:
    def __init__(self, model_path="{os.path.basename(tflite_path)}"):
        """Initialize the detector with TFLite model."""
        self.model_path = model_path
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        # Get input and output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        # Input shape
        self.input_shape = self.input_details[0]['shape']
        print(f"Model loaded. Input shape: {{self.input_shape}}")

    def preprocess_image(self, image_path):
        """Preprocess image for inference."""
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        return img

    def predict(self, image_path):
        """Make prediction on image."""
        # Preprocess
        input_data = self.preprocess_image(image_path)

        # Run inference
        start_time = time.time()
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        inference_time = time.time() - start_time

        # Process output
        probability = output_data[0][0]
        predicted_class = int(probability > 0.5)
        class_name = "Crop" if predicted_class == 1 else "Weed"

        return {{
            'class_name': class_name,
            'probability': float(probability),
            'inference_time_ms': inference_time * 1000
        }}

    def predict_from_camera(self, camera_index=0):
        """Continuous prediction from camera feed."""
        cap = cv2.VideoCapture(camera_index)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Save frame temporarily
                temp_path = "/tmp/current_frame.jpg"
                cv2.imwrite(temp_path, frame)

                # Predict
                result = self.predict(temp_path)

                # Display result
                text = f"{{result['class_name']}} ({{result['probability']:.2f}})"
                cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                           1, (0, 255, 0), 2)

                cv2.imshow('Weed Detection', frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = RaspberryPiWeedDetector()

    # Example usage
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        result = detector.predict(image_path)
        print(f"Result: {{result}}")
    else:
        print("Starting camera feed (press 'q' to quit)...")
        detector.predict_from_camera()
'''

        script_path = os.path.join(self.output_dir, "raspberry_pi_detector.py")
        with open(script_path, 'w') as f:
            f.write(script_content)

        print(f"Raspberry Pi deployment script created: {script_path}")

        # Create requirements file for Pi
        pi_requirements = """tflite-runtime>=2.5.0
opencv-python>=4.5.0
numpy>=1.19.0
"""
        requirements_path = os.path.join(self.output_dir, "requirements_pi.txt")
        with open(requirements_path, 'w') as f:
            f.write(pi_requirements)

        print(f"Pi requirements file created: {requirements_path}")

def main():
    """
    Main optimization function.
    """
    print("🔧 Model Optimization for Raspberry Pi")
    print("=" * 50)

    # Configuration
    MODEL_PATH = "../models/weed_detector_simple.h5"  # Update this path
    DATASET_DIR = "../dataset"

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file not found: {MODEL_PATH}")
        print("Please train a model first using train_model.py")
        return

    try:
        # Initialize optimizer
        optimizer = ModelOptimizer(MODEL_PATH)

        # Create representative dataset for quantization
        representative_dataset = optimizer.create_representative_dataset(DATASET_DIR)

        # Convert to TFLite with different optimization levels
        print("\\n1. Converting with default optimization...")
        tflite_path_default = optimizer.convert_to_tflite("default")

        print("\\n2. Converting with size optimization...")
        tflite_path_size = optimizer.convert_to_tflite("size")

        print("\\n3. Converting with quantization...")
        tflite_path_quantized = optimizer.convert_to_tflite(
            "default",
            quantization=True,
            representative_dataset=representative_dataset
        )

        # Benchmark models
        if tflite_path_default:
            print("\\n📊 Benchmarking default TFLite model...")
            optimizer.benchmark_tflite_model(tflite_path_default)

        if tflite_path_quantized:
            print("\\n📊 Benchmarking quantized TFLite model...")
            optimizer.benchmark_tflite_model(tflite_path_quantized)

        # Create deployment script
        print("\\n📝 Creating Raspberry Pi deployment script...")
        best_model = tflite_path_quantized if tflite_path_quantized else tflite_path_default
        optimizer.create_raspberry_pi_deployment_script(best_model)

        print("\\n✅ Model optimization completed!")
        print("\\nRecommendations for Raspberry Pi:")
        print("- Use the quantized model for best performance")
        print("- Install tflite-runtime instead of full TensorFlow")
        print("- Consider using Pi Camera for real-time detection")

    except Exception as e:
        print(f"❌ Optimization failed: {{str(e)}}")

if __name__ == "__main__":
    main()
'''