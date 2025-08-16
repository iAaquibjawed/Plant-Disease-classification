# Enhanced Dataset Manager for Plant Disease Recognition - 6 Classes
# Handles multiple datasets and creates comprehensive disease classification data

import os
import zipfile
import subprocess
import sys
from pathlib import Path
import shutil
from typing import Tuple, Optional, List
import requests
from tqdm import tqdm
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import json


class EnhancedKaggleDatasetManager:
    """
    Enhanced manager for plant disease datasets supporting 6+ disease classes
    """

    def __init__(self):
        self.base_dir = Path("datasets")
        self.enhanced_dataset_dir = self.base_dir / "enhanced-plant-disease"

        # Multiple dataset sources for comprehensive coverage
        self.dataset_sources = {
            'primary': "rashikrahmanpritom/plant-disease-recognition-dataset",
            'secondary': "abdallahalidev/plantvillage-dataset",
            'tertiary': "emmarex/plantdisease"
        }

        # Enhanced disease classes with more comprehensive coverage
        self.enhanced_classes = {
            'Healthy': {
                'keywords': ['healthy', 'normal', 'good'],
                'color_profile': 'green_dominant',
                'description': 'No visible disease symptoms'
            },
            'Bacterial_Blight': {
                'keywords': ['bacterial', 'blight', 'bacteria'],
                'color_profile': 'brown_spots',
                'description': 'Bacterial infection causing leaf spots'
            },
            'Brown_Spot': {
                'keywords': ['brown', 'spot', 'leaf_spot'],
                'color_profile': 'brown_lesions',
                'description': 'Fungal disease with brown lesions'
            },
            'Leaf_Blast': {
                'keywords': ['blast', 'leaf_blast', 'rice_blast'],
                'color_profile': 'diamond_lesions',
                'description': 'Fungal disease with diamond-shaped lesions'
            },
            'Powdery_Mildew': {
                'keywords': ['powdery', 'mildew', 'white'],
                'color_profile': 'white_powder',
                'description': 'White powdery fungal growth'
            },
            'Rust': {
                'keywords': ['rust', 'orange', 'pustules'],
                'color_profile': 'orange_brown',
                'description': 'Orange/brown rust pustules'
            }
        }

    def setup_kaggle_api(self) -> bool:
        """Setup Kaggle API with enhanced error handling"""
        try:
            import kaggle
            print("✅ Kaggle API already installed")
            return True
        except ImportError:
            print("📦 Installing Kaggle API...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
                import kaggle
                print("✅ Kaggle API installed successfully")
                return True
            except Exception as e:
                print(f"❌ Failed to install Kaggle API: {e}")
                return False

    def download_multiple_datasets(self) -> bool:
        """Download and merge multiple datasets for comprehensive coverage"""
        if not self.setup_kaggle_api():
            return False

        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()
            print("✅ Kaggle credentials verified")
        except Exception as e:
            print(f"❌ Kaggle authentication failed: {e}")
            return False

        # Create base directory
        self.base_dir.mkdir(exist_ok=True)

        successful_downloads = 0

        for source_name, dataset_name in self.dataset_sources.items():
            try:
                print(f"\n📥 Downloading {source_name} dataset: {dataset_name}")

                # Download to temporary directory
                temp_dir = self.base_dir / f"temp_{source_name}"
                temp_dir.mkdir(exist_ok=True)

                api.dataset_download_files(
                    dataset_name,
                    path=str(temp_dir),
                    unzip=True
                )

                print(f"✅ {source_name} dataset downloaded successfully")
                successful_downloads += 1

            except Exception as e:
                print(f"⚠️  Failed to download {source_name} dataset: {e}")
                continue

        if successful_downloads > 0:
            print(f"\n✅ Successfully downloaded {successful_downloads} datasets")
            return True
        else:
            print("\n❌ Failed to download any datasets")
            return False

    def organize_enhanced_dataset(self) -> bool:
        """Organize multiple datasets into enhanced 6-class structure"""
        try:
            print("\n📁 Organizing enhanced dataset structure...")

            # Create enhanced dataset directory
            if self.enhanced_dataset_dir.exists():
                shutil.rmtree(self.enhanced_dataset_dir)
            self.enhanced_dataset_dir.mkdir(parents=True, exist_ok=True)

            # Create class directories
            for class_name in self.enhanced_classes.keys():
                class_dir = self.enhanced_dataset_dir / class_name
                class_dir.mkdir(exist_ok=True)

            # Process each temporary dataset
            total_images = 0

            for source_name in self.dataset_sources.keys():
                temp_dir = self.base_dir / f"temp_{source_name}"
                if temp_dir.exists():
                    images_processed = self._process_dataset_source(temp_dir, source_name)
                    total_images += images_processed
                    print(f"✅ Processed {images_processed} images from {source_name}")

            # If insufficient real data, generate synthetic data
            min_images_per_class = 150
            for class_name in self.enhanced_classes.keys():
                class_dir = self.enhanced_dataset_dir / class_name
                current_count = len(list(class_dir.glob("*")))

                if current_count < min_images_per_class:
                    needed = min_images_per_class - current_count
                    print(f"🎭 Generating {needed} synthetic images for {class_name}")
                    self._generate_synthetic_images(class_name, needed)

            print(f"\n✅ Enhanced dataset organization completed")
            return True

        except Exception as e:
            print(f"❌ Error organizing enhanced dataset: {e}")
            return False

    def _process_dataset_source(self, source_dir: Path, source_name: str) -> int:
        """Process a single dataset source and categorize images"""
        images_processed = 0

        # Search for image files recursively
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

        for root, dirs, files in os.walk(source_dir):
            for file in files:
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    file_path = Path(root) / file

                    # Determine class based on directory name and file name
                    target_class = self._classify_image_by_path(file_path)

                    if target_class:
                        target_dir = self.enhanced_dataset_dir / target_class
                        new_name = f"{source_name}_{images_processed:04d}_{file}"

                        try:
                            # Copy and potentially augment image
                            self._copy_and_process_image(file_path, target_dir / new_name)
                            images_processed += 1
                        except Exception as e:
                            print(f"⚠️  Failed to process {file}: {e}")
                            continue

        return images_processed

    def _classify_image_by_path(self, file_path: Path) -> Optional[str]:
        """Classify image based on directory structure and filename"""
        path_str = str(file_path).lower()

        # Check each enhanced class for keyword matches
        for class_name, class_info in self.enhanced_classes.items():
            for keyword in class_info['keywords']:
                if keyword in path_str:
                    return class_name

        # Fallback classification based on common patterns
        if any(word in path_str for word in ['healthy', 'normal', 'good']):
            return 'Healthy'
        elif any(word in path_str for word in ['bacterial', 'blight']):
            return 'Bacterial_Blight'
        elif any(word in path_str for word in ['brown', 'spot']):
            return 'Brown_Spot'
        elif any(word in path_str for word in ['blast', 'rice']):
            return 'Leaf_Blast'
        elif any(word in path_str for word in ['powdery', 'mildew']):
            return 'Powdery_Mildew'
        elif any(word in path_str for word in ['rust', 'orange']):
            return 'Rust'

        return None

    def _copy_and_process_image(self, source_path: Path, target_path: Path):
        """Copy image and apply basic preprocessing"""
        try:
            # Load image
            img = Image.open(source_path)

            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')

            # Resize to standard size
            img = img.resize((224, 224), Image.Resampling.LANCZOS)

            # Save processed image
            img.save(target_path, 'JPEG', quality=95)

        except Exception as e:
            # Fallback: simple copy
            shutil.copy2(source_path, target_path)

    def _generate_synthetic_images(self, class_name: str, count: int):
        """Generate synthetic images for classes with insufficient data"""
        class_dir = self.enhanced_dataset_dir / class_name
        class_info = self.enhanced_classes[class_name]

        for i in range(count):
            # Create base image
            img = self._create_base_plant_image()

            # Apply disease-specific modifications
            img = self._apply_disease_pattern(img, class_info['color_profile'])

            # Save synthetic image
            filename = f"synthetic_{class_name}_{i:04d}.jpg"
            img.save(class_dir / filename, 'JPEG', quality=90)

    def _create_base_plant_image(self) -> Image.Image:
        """Create a base plant leaf image"""
        # Create 224x224 image with green base
        img = Image.new('RGB', (224, 224), (60, 120, 60))
        draw = ImageDraw.Draw(img)

        # Add leaf-like patterns
        # Main leaf shape
        leaf_points = [
            (50, 100), (80, 50), (144, 50), (174, 100),
            (144, 174), (80, 174)
        ]
        draw.polygon(leaf_points, fill=(80, 140, 80))

        # Leaf veins
        draw.line([(112, 50), (112, 174)], fill=(70, 130, 70), width=3)
        draw.line([(80, 80), (144, 80)], fill=(70, 130, 70), width=2)
        draw.line([(80, 120), (144, 120)], fill=(70, 130, 70), width=2)
        draw.line([(80, 144), (144, 144)], fill=(70, 130, 70), width=2)

        # Add some texture
        for _ in range(20):
            x, y = np.random.randint(60, 164, 2)
            color = (
                int(80 + np.random.normal(0, 10)),
                int(140 + np.random.normal(0, 15)),
                int(80 + np.random.normal(0, 10))
            )
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=color)

        return img

    def _apply_disease_pattern(self, img: Image.Image, pattern_type: str) -> Image.Image:
        """Apply disease-specific visual patterns to base image"""
        draw = ImageDraw.Draw(img)

        if pattern_type == 'green_dominant':
            # Keep healthy appearance, maybe enhance green
            enhancer = ImageEnhance.Color(img)
            img = enhancer.enhance(1.2)

        elif pattern_type == 'brown_spots':
            # Add brown bacterial spots
            for _ in range(np.random.randint(5, 15)):
                x, y = np.random.randint(60, 164, 2)
                size = np.random.randint(3, 8)
                draw.ellipse([x - size, y - size, x + size, y + size],
                             fill=(101, 67, 33))

        elif pattern_type == 'brown_lesions':
            # Add brown lesions with darker borders
            for _ in range(np.random.randint(3, 8)):
                x, y = np.random.randint(70, 154, 2)
                size = np.random.randint(5, 12)
                # Outer dark border
                draw.ellipse([x - size - 1, y - size - 1, x + size + 1, y + size + 1],
                             fill=(80, 50, 20))
                # Inner brown lesion
                draw.ellipse([x - size, y - size, x + size, y + size],
                             fill=(139, 90, 43))

        elif pattern_type == 'diamond_lesions':
            # Add diamond-shaped blast lesions
            for _ in range(np.random.randint(2, 6)):
                x, y = np.random.randint(80, 144, 2)
                size = np.random.randint(6, 10)
                # Diamond shape
                points = [(x, y - size), (x + size, y), (x, y + size), (x - size, y)]
                draw.polygon(points, fill=(160, 82, 45))

        elif pattern_type == 'white_powder':
            # Add white powdery patches
            for _ in range(np.random.randint(8, 20)):
                x, y = np.random.randint(70, 154, 2)
                size = np.random.randint(2, 6)
                opacity = np.random.randint(180, 255)
                draw.ellipse([x - size, y - size, x + size, y + size],
                             fill=(opacity, opacity, opacity))

        elif pattern_type == 'orange_brown':
            # Add orange/brown rust pustules
            for _ in range(np.random.randint(10, 25)):
                x, y = np.random.randint(70, 154, 2)
                size = np.random.randint(1, 4)
                rust_colors = [(255, 140, 0), (218, 165, 32), (184, 134, 11)]
                color = rust_colors[np.random.randint(0, len(rust_colors))]
                draw.ellipse([x - size, y - size, x + size, y + size], fill=color)

        return img

    def create_enhanced_dataset_info(self) -> dict:
        """Create comprehensive dataset information"""
        info = {
            'dataset_name': 'Enhanced Plant Disease Recognition - 6 Classes',
            'total_classes': len(self.enhanced_classes),
            'classes': {},
            'total_images': 0,
            'dataset_path': str(self.enhanced_dataset_dir),
            'creation_date': str(Path().cwd()),
            'class_descriptions': self.enhanced_classes
        }

        for class_name in self.enhanced_classes.keys():
            class_dir = self.enhanced_dataset_dir / class_name
            if class_dir.exists():
                image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
                count = len(image_files)
                info['classes'][class_name] = {
                    'count': count,
                    'percentage': 0,  # Will calculate later
                    'description': self.enhanced_classes[class_name]['description']
                }
                info['total_images'] += count

        # Calculate percentages
        if info['total_images'] > 0:
            for class_name in info['classes']:
                info['classes'][class_name]['percentage'] = \
                    (info['classes'][class_name]['count'] / info['total_images']) * 100

        return info

    def cleanup_temp_directories(self):
        """Clean up temporary download directories"""
        print("\n🗑️  Cleaning up temporary directories...")
        for source_name in self.dataset_sources.keys():
            temp_dir = self.base_dir / f"temp_{source_name}"
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
                print(f"   Removed temp_{source_name}")

    def setup_enhanced_dataset(self, force_download: bool = False) -> Tuple[bool, str]:
        """Complete enhanced dataset setup pipeline"""
        print("🌱 Enhanced Plant Disease Dataset Setup - 6 Classes")
        print("=" * 60)

        # Check if enhanced dataset already exists
        if not force_download and self.enhanced_dataset_dir.exists():
            existing_info = self.create_enhanced_dataset_info()
            if existing_info['total_images'] > 500:  # Minimum threshold
                print("✅ Enhanced dataset already exists with sufficient data")
                self._display_dataset_summary(existing_info)
                return True, str(self.enhanced_dataset_dir)

        # Step 1: Download multiple datasets
        print("\n📥 Step 1: Downloading multiple datasets...")
        if not self.download_multiple_datasets():
            print("⚠️  Dataset download failed, creating synthetic dataset...")
            return self._create_synthetic_only_dataset()

        # Step 2: Organize enhanced dataset
        print("\n📁 Step 2: Organizing enhanced dataset...")
        if not self.organize_enhanced_dataset():
            print("❌ Failed to organize enhanced dataset")
            return False, "Organization failed"

        # Step 3: Create dataset information
        print("\n📊 Step 3: Creating dataset information...")
        info = self.create_enhanced_dataset_info()

        # Step 4: Save dataset information
        info_path = self.enhanced_dataset_dir / "dataset_info.json"
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)

        # Step 5: Display summary
        self._display_dataset_summary(info)

        # Step 6: Cleanup
        self.cleanup_temp_directories()

        if info['total_images'] > 0:
            print("\n✅ Enhanced dataset setup completed successfully!")
            return True, str(self.enhanced_dataset_dir)
        else:
            print("\n❌ No images found in enhanced dataset")
            return False, "No images found"

    def _create_synthetic_only_dataset(self) -> Tuple[bool, str]:
        """Create dataset using only synthetic images"""
        print("🎭 Creating synthetic-only enhanced dataset...")

        # Create directory structure
        if self.enhanced_dataset_dir.exists():
            shutil.rmtree(self.enhanced_dataset_dir)
        self.enhanced_dataset_dir.mkdir(parents=True, exist_ok=True)

        # Generate synthetic images for each class
        images_per_class = 200

        for class_name in self.enhanced_classes.keys():
            class_dir = self.enhanced_dataset_dir / class_name
            class_dir.mkdir(exist_ok=True)

            print(f"🎨 Generating {images_per_class} synthetic {class_name} images...")
            self._generate_synthetic_images(class_name, images_per_class)

        # Create and save dataset info
        info = self.create_enhanced_dataset_info()
        info_path = self.enhanced_dataset_dir / "dataset_info.json"
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)

        print(f"✅ Synthetic enhanced dataset created with {info['total_images']} images")
        return True, str(self.enhanced_dataset_dir)

    def _display_dataset_summary(self, info: dict):
        """Display comprehensive dataset summary"""
        print(f"\n📊 Enhanced Dataset Summary:")
        print("=" * 50)
        print(f"Dataset Path: {info['dataset_path']}")
        print(f"Total Classes: {info['total_classes']}")
        print(f"Total Images: {info['total_images']}")
        print(f"\nClass Distribution:")

        for class_name, class_info in info['classes'].items():
            print(f"  🦠 {class_name}:")
            print(f"     Images: {class_info['count']} ({class_info['percentage']:.1f}%)")
            print(f"     Description: {class_info['description']}")

        # Dataset quality assessment
        print(f"\n📈 Dataset Quality Assessment:")
        if info['total_images'] >= 1000:
            print("✅ Excellent: Large dataset suitable for robust training")
        elif info['total_images'] >= 600:
            print("✅ Good: Sufficient data for effective training")
        elif info['total_images'] >= 300:
            print("⚠️  Fair: May need data augmentation for best results")
        else:
            print("❌ Poor: Consider adding more images or using transfer learning")

        # Class balance assessment
        percentages = [class_info['percentage'] for class_info in info['classes'].values()]
        balance_ratio = max(percentages) / min(percentages) if min(percentages) > 0 else float('inf')

        if balance_ratio <= 2.0:
            print("✅ Well-balanced classes")
        elif balance_ratio <= 4.0:
            print("⚠️  Moderately imbalanced classes")
        else:
            print("❌ Highly imbalanced classes - consider class weighting")


# Utility functions for easy usage
def setup_enhanced_plant_disease_dataset(force_download: bool = False) -> Tuple[bool, str]:
    """
    Easy setup function for enhanced plant disease dataset with 6 classes
    """
    manager = EnhancedKaggleDatasetManager()
    return manager.setup_enhanced_dataset(force_download)


def create_sample_enhanced_dataset() -> str:
    """
    Create a sample enhanced dataset for testing
    """
    print("🎭 Creating sample enhanced dataset for testing...")
    manager = EnhancedKaggleDatasetManager()
    success, dataset_path = manager._create_synthetic_only_dataset()

    if success:
        print(f"✅ Sample enhanced dataset created at: {dataset_path}")
        return dataset_path
    else:
        print("❌ Failed to create sample dataset")
        return ""


if __name__ == "__main__":
    # Test the enhanced dataset manager
    print("🧪 Testing Enhanced Dataset Manager")

    # Option 1: Try to setup with real datasets
    success, dataset_path = setup_enhanced_plant_disease_dataset()

    if not success:
        print("\n🔄 Real dataset setup failed, creating synthetic dataset...")
        dataset_path = create_sample_enhanced_dataset()

    if dataset_path:
        print(f"\n🎉 Enhanced dataset ready at: {dataset_path}")
        print("You can now run the enhanced plant disease classifier!")
    else:
        print("\n❌ Failed to setup enhanced dataset")