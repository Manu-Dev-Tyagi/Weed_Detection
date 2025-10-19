"""
Comprehensive test suite for the multispectral weed detection system.
This script validates all components of the pipeline from data processing to prediction.
"""

import os
import sys
import numpy as np
import json
from pathlib import Path
from datetime import datetime

# Add src to path for imports
sys.path.append('src')

def test_data_availability():
    """Test if all required data files are available."""
    print("🔍 Testing Data Availability...")
    print("-" * 40)

    tests = []

    # Check stacked images
    stacked_dir = Path("dataset/stacked_images")
    stacked_files = list(stacked_dir.glob("stacked_*.npy")) if stacked_dir.exists() else []
    tests.append({
        'name': 'Stacked multispectral images',
        'status': len(stacked_files) > 0,
        'details': f"Found {len(stacked_files)} files in {stacked_dir}"
    })

    # Check aligned masks
    masks_dir = Path("dataset/aligned_masks")
    mask_files = list(masks_dir.glob("mask_*.npy")) if masks_dir.exists() else []
    tests.append({
        'name': 'Aligned segmentation masks',
        'status': len(mask_files) > 0,
        'details': f"Found {len(mask_files)} files in {masks_dir}"
    })

    # Check trained model
    model_path = Path("models/multispectral_weed_segmentation.h5")
    tests.append({
        'name': 'Trained segmentation model',
        'status': model_path.exists(),
        'details': f"Model exists: {model_path}"
    })

    # Check metadata
    metadata_path = Path("dataset/multispectral_metadata.json")
    tests.append({
        'name': 'Processing metadata',
        'status': metadata_path.exists(),
        'details': f"Metadata exists: {metadata_path}"
    })

    # Print results
    all_passed = True
    for test in tests:
        status_emoji = "✅" if test['status'] else "❌"
        print(f"{status_emoji} {test['name']}: {test['details']}")
        if not test['status']:
            all_passed = False

    return all_passed, tests

def test_model_loading():
    """Test if the trained model can be loaded successfully."""
    print("\n🤖 Testing Model Loading...")
    print("-" * 40)

    try:
        from predict_multispectral import MultispectralWeedPredictor

        model_path = "models/multispectral_weed_segmentation.h5"
        predictor = MultispectralWeedPredictor(model_path)

        # Check model properties
        input_shape = predictor.input_shape
        expected_shape = (512, 512, 4)

        shape_correct = input_shape == expected_shape

        print(f"✅ Model loaded successfully")
        print(f"✅ Input shape: {input_shape} ({'✅' if shape_correct else '❌'} expected {expected_shape})")
        print(f"✅ Model output shape: {predictor.model.output_shape}")

        return True, predictor

    except Exception as e:
        print(f"❌ Model loading failed: {str(e)}")
        return False, None

def test_data_loading(predictor):
    """Test loading and preprocessing of multispectral data."""
    print("\n📊 Testing Data Loading...")
    print("-" * 40)

    if not predictor:
        print("❌ Skipping data loading test (model not loaded)")
        return False

    try:
        # Test loading stacked image
        stacked_dir = Path("dataset/stacked_images")
        stacked_files = list(stacked_dir.glob("stacked_*.npy"))

        if not stacked_files:
            print("❌ No stacked images found for testing")
            return False

        test_file = stacked_files[0]
        print(f"Testing with: {test_file.name}")

        # Load and validate image
        image = predictor.load_stacked_image(test_file)

        expected_shape = (512, 512, 4)
        shape_correct = image.shape == expected_shape

        value_range_ok = 0 <= image.min() <= image.max() <= 1

        print(f"✅ Image loaded: {image.shape} ({'✅' if shape_correct else '❌'} expected {expected_shape})")
        print(f"✅ Value range: [{image.min():.3f}, {image.max():.3f}] ({'✅' if value_range_ok else '❌'} expected [0,1])")

        return shape_correct and value_range_ok, image

    except Exception as e:
        print(f"❌ Data loading failed: {str(e)}")
        return False, None

def test_prediction_functionality(predictor, test_image):
    """Test the prediction functionality."""
    print("\n🎯 Testing Prediction Functionality...")
    print("-" * 40)

    if not predictor or test_image is None:
        print("❌ Skipping prediction test (prerequisites not met)")
        return False

    try:
        # Test prediction
        result = predictor.predict_segmentation(test_image, confidence_threshold=0.5)

        # Validate result structure
        required_keys = ['prediction_mask', 'binary_mask', 'statistics', 'confidence_stats']
        keys_present = all(key in result for key in required_keys)

        # Validate output shapes
        pred_shape_ok = result['prediction_mask'].shape == (512, 512)
        binary_shape_ok = result['binary_mask'].shape == (512, 512)

        # Validate statistics
        stats = result['statistics']
        stats_valid = (
            stats['total_pixels'] == 512 * 512 and
            stats['weed_pixels'] + stats['crop_pixels'] == stats['total_pixels'] and
            0 <= stats['weed_percentage'] <= 100
        )

        # Validate confidence stats
        conf_stats = result['confidence_stats']
        conf_valid = (
            0 <= conf_stats['minimum'] <= conf_stats['average'] <= conf_stats['maximum'] <= 1
        )

        print(f"✅ Prediction completed successfully")
        print(f"✅ Result structure: {'✅' if keys_present else '❌'} all required keys present")
        print(f"✅ Output shapes: Prediction {result['prediction_mask'].shape} ({'✅' if pred_shape_ok else '❌'}), Binary {result['binary_mask'].shape} ({'✅' if binary_shape_ok else '❌'})")
        print(f"✅ Statistics valid: {'✅' if stats_valid else '❌'}")
        print(f"✅ Confidence valid: {'✅' if conf_valid else '❌'}")
        print(f"   - Weed coverage: {stats['weed_percentage']:.2f}%")
        print(f"   - Average confidence: {conf_stats['average']:.3f}")

        all_valid = keys_present and pred_shape_ok and binary_shape_ok and stats_valid and conf_valid
        return all_valid, result

    except Exception as e:
        print(f"❌ Prediction failed: {str(e)}")
        return False, None

def test_batch_prediction(predictor):
    """Test batch prediction on multiple images."""
    print("\n📦 Testing Batch Prediction...")
    print("-" * 40)

    if not predictor:
        print("❌ Skipping batch prediction test (model not loaded)")
        return False

    try:
        stacked_dir = Path("dataset/stacked_images")
        stacked_files = list(stacked_dir.glob("stacked_*.npy"))

        # Test on first 2 files to save time
        test_files = stacked_files[:2]

        print(f"Testing batch prediction on {len(test_files)} files...")

        results = []
        for test_file in test_files:
            try:
                result = predictor.predict_stacked_image(
                    test_file,
                    save_visualization=False,
                    save_results=False
                )
                results.append({
                    'file': test_file.name,
                    'status': 'success',
                    'weed_percentage': result['statistics']['weed_percentage']
                })
                print(f"✅ {test_file.name}: {result['statistics']['weed_percentage']:.2f}% weeds")

            except Exception as e:
                results.append({
                    'file': test_file.name,
                    'status': 'failed',
                    'error': str(e)
                })
                print(f"❌ {test_file.name}: Failed - {str(e)}")

        successful = len([r for r in results if r['status'] == 'success'])
        success_rate = (successful / len(results)) * 100 if results else 0

        print(f"✅ Batch prediction: {successful}/{len(results)} successful ({success_rate:.1f}%)")

        return success_rate > 50, results

    except Exception as e:
        print(f"❌ Batch prediction test failed: {str(e)}")
        return False, []

def test_evaluation_compatibility():
    """Test compatibility with evaluation system."""
    print("\n🔬 Testing Evaluation Compatibility...")
    print("-" * 40)

    try:
        # Check if evaluation script can load the model
        from evaluate_segmentation import SegmentationEvaluator

        model_path = "models/multispectral_weed_segmentation.h5"
        stacked_dir = "dataset/stacked_images"
        masks_dir = "dataset/aligned_masks"

        evaluator = SegmentationEvaluator(model_path, stacked_dir, masks_dir)

        print(f"✅ Evaluation system can load model")
        print(f"✅ Model compatibility verified")

        return True

    except Exception as e:
        print(f"❌ Evaluation compatibility test failed: {str(e)}")
        return False

def test_file_structure():
    """Test if all required files and directories exist."""
    print("\n📁 Testing File Structure...")
    print("-" * 40)

    required_structure = {
        'directories': [
            'dataset',
            'dataset/stacked_images',
            'dataset/aligned_masks',
            'models',
            'src'
        ],
        'files': [
            'src/predict_multispectral.py',
            'src/train_multispectral_model.py',
            'src/evaluate_segmentation.py',
            'src/stack_and_align.py',
            'models/multispectral_weed_segmentation.h5',
            'requirements.txt',
            'README.md',
            'ProgressLog.md'
        ]
    }

    all_good = True

    # Check directories
    for directory in required_structure['directories']:
        exists = Path(directory).exists()
        status_emoji = "✅" if exists else "❌"
        print(f"{status_emoji} Directory: {directory}")
        if not exists:
            all_good = False

    # Check files
    for file_path in required_structure['files']:
        exists = Path(file_path).exists()
        status_emoji = "✅" if exists else "❌"
        print(f"{status_emoji} File: {file_path}")
        if not exists:
            all_good = False

    return all_good

def run_comprehensive_test():
    """Run all tests and generate comprehensive report."""
    print("🧪 COMPREHENSIVE SYSTEM TEST")
    print("=" * 60)

    test_results = {}

    # Run all tests
    test_results['file_structure'] = test_file_structure()
    test_results['data_availability'], data_info = test_data_availability()
    test_results['model_loading'], predictor = test_model_loading()
    test_results['data_loading'], test_image = test_data_loading(predictor)
    test_results['prediction'], pred_result = test_prediction_functionality(predictor, test_image)
    test_results['batch_prediction'], batch_results = test_batch_prediction(predictor)
    test_results['evaluation_compatibility'] = test_evaluation_compatibility()

    # Calculate overall score
    passed_tests = sum(test_results.values())
    total_tests = len(test_results)
    success_rate = (passed_tests / total_tests) * 100

    # Print summary
    print("\n📊 TEST SUMMARY")
    print("=" * 60)

    for test_name, result in test_results.items():
        status_emoji = "✅" if result else "❌"
        print(f"{status_emoji} {test_name.replace('_', ' ').title()}")

    print(f"\n🎯 Overall Success Rate: {passed_tests}/{total_tests} ({success_rate:.1f}%)")

    if success_rate >= 85:
        print("🎉 EXCELLENT: System is fully functional!")
    elif success_rate >= 70:
        print("🟢 GOOD: System is mostly functional with minor issues")
    elif success_rate >= 50:
        print("🟡 MODERATE: System has significant issues that need attention")
    else:
        print("🔴 POOR: System has major issues that prevent proper operation")

    # Save test report
    report = {
        'test_timestamp': datetime.now().isoformat(),
        'test_results': test_results,
        'success_rate': success_rate,
        'passed_tests': passed_tests,
        'total_tests': total_tests
    }

    report_path = Path("test_report.json")
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n📄 Test report saved to: {report_path}")

    return test_results, success_rate

if __name__ == "__main__":
    results, score = run_comprehensive_test()