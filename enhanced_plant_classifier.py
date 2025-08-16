# Enhanced Plant Disease Classifier - 6 Classes
# Supports multiple plant diseases for comprehensive agricultural monitoring

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os
from pathlib import Path

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)


class EnhancedPlantDiseaseClassifier:
    def __init__(self):
        self.model = None
        self.history = None
        self.class_names = []
        self.img_height = 224
        self.img_width = 224

        # Enhanced class definitions with descriptions
        self.disease_info = {
            'Healthy': {
                'description': 'No visible disease symptoms',
                'severity': 'None',
                'treatment': 'Maintain current care routine'
            },
            'Bacterial_Blight': {
                'description': 'Bacterial infection causing leaf spots and wilting',
                'severity': 'Moderate to High',
                'treatment': 'Copper-based fungicides, remove infected parts'
            },
            'Brown_Spot': {
                'description': 'Fungal disease causing brown lesions on leaves',
                'severity': 'Moderate',
                'treatment': 'Fungicide application, improve air circulation'
            },
            'Leaf_Blast': {
                'description': 'Fungal disease causing diamond-shaped lesions',
                'severity': 'High',
                'treatment': 'Resistant varieties, fungicide sprays'
            },
            'Powdery_Mildew': {
                'description': 'White powdery fungal growth on leaves',
                'severity': 'Moderate',
                'treatment': 'Sulfur-based treatments, reduce humidity'
            },
            'Rust': {
                'description': 'Orange/brown rust pustules on leaves',
                'severity': 'Moderate to High',
                'treatment': 'Fungicide rotation, resistant cultivars'
            }
        }

    def load_and_preprocess_data(self, data_dir):
        """Load and preprocess the enhanced plant disease dataset"""
        print("Loading and preprocessing enhanced plant disease data...")

        # Create datasets with increased batch size for more classes
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset="training",
            seed=123,
            image_size=(self.img_height, self.img_width),
            batch_size=64  # Increased batch size
        )

        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset="validation",
            seed=123,
            image_size=(self.img_height, self.img_width),
            batch_size=64
        )

        # Get class names
        self.class_names = train_ds.class_names
        print(f"Disease classes found: {self.class_names}")
        print(f"Total classes: {len(self.class_names)}")

        # Display class information
        self.display_class_info()

        # Configure for performance
        AUTOTUNE = tf.data.AUTOTUNE
        train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
        val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

        return train_ds, val_ds

    def display_class_info(self):
        """Display information about each disease class"""
        print("\n🦠 Disease Information:")
        print("=" * 60)
        for class_name in self.class_names:
            if class_name in self.disease_info:
                info = self.disease_info[class_name]
                print(f"\n📋 {class_name}:")
                print(f"   Description: {info['description']}")
                print(f"   Severity: {info['severity']}")
                print(f"   Treatment: {info['treatment']}")
            else:
                print(f"\n📋 {class_name}: New disease class detected")

    def build_enhanced_model(self, num_classes):
        """Build enhanced model for multi-class plant disease classification"""
        print(f"Building enhanced model for {num_classes} disease classes...")

        # Enhanced data augmentation for better generalization
        data_augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.3),
            layers.RandomZoom(0.2),
            layers.RandomContrast(0.2),
            layers.RandomBrightness(0.2),
            layers.RandomTranslation(0.1, 0.1)
        ])

        # Use EfficientNetB0 for better performance with more classes
        try:
            base_model = tf.keras.applications.EfficientNetB0(
                input_shape=(224, 224, 3),
                include_top=False,
                weights='imagenet'
            )
            preprocess_input = tf.keras.applications.efficientnet.preprocess_input
        except:
            # Fallback to MobileNetV2 if EfficientNet is not available
            print("⚠️  EfficientNetB0 not available, using MobileNetV2")
            base_model = tf.keras.applications.MobileNetV2(
                input_shape=(224, 224, 3),
                include_top=False,
                weights='imagenet'
            )
            preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

        base_model.trainable = False  # Freeze initially

        # Build enhanced model architecture
        inputs = tf.keras.Input(shape=(224, 224, 3))
        x = data_augmentation(inputs)
        x = preprocess_input(x)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)

        # Additional dense layers for complex pattern recognition
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)

        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

        outputs = layers.Dense(num_classes, activation='softmax')(x)

        self.model = tf.keras.Model(inputs, outputs)

        # Enhanced compilation with compatible metrics
        try:
            # Try to use top-k accuracy
            top_k_metric = tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name='top_2_accuracy')
            metrics = ['accuracy', top_k_metric]
        except:
            # Fallback to just accuracy if top-k is not available
            print("⚠️  Top-2 accuracy not available, using accuracy only")
            metrics = ['accuracy']

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss='sparse_categorical_crossentropy',
            metrics=metrics
        )

        return self.model

    def train_enhanced_model(self, train_ds, val_ds, epochs=30):
        """Train the enhanced model with advanced callbacks"""
        print("Training enhanced model...")

        # Enhanced callbacks for better training
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.3,
                patience=5,
                min_lr=1e-8,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                'best_plant_disease_model.keras',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]

        self.history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )

        return self.history

    def fine_tune_enhanced_model(self, train_ds, val_ds, epochs=15):
        """Enhanced fine-tuning for multi-class classification"""
        print("Fine-tuning enhanced model...")

        # Unfreeze more layers for complex disease pattern recognition
        self.model.layers[3].trainable = True  # Unfreeze base model

        # Freeze early layers, unfreeze more top layers
        for layer in self.model.layers[3].layers[:-30]:
            layer.trainable = False

        # Compile with even lower learning rate and compatible metrics
        try:
            # Try to use top-k accuracy
            top_k_metric = tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name='top_2_accuracy')
            metrics = ['accuracy', top_k_metric]
        except:
            # Fallback to just accuracy if top-k is not available
            metrics = ['accuracy']

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
            loss='sparse_categorical_crossentropy',
            metrics=metrics
        )

        # Continue training
        initial_epochs = len(self.history.history['loss'])

        history_fine = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=initial_epochs + epochs,
            initial_epoch=initial_epochs,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor='val_accuracy',
                    patience=7,
                    restore_best_weights=True
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=3,
                    min_lr=1e-9
                )
            ]
        )

        # Safely extend history - only extend keys that exist in both
        for key in self.history.history.keys():
            if key in history_fine.history:
                self.history.history[key].extend(history_fine.history[key])

    def evaluate_enhanced_model(self, test_ds):
        """Enhanced evaluation with additional metrics"""
        print("Evaluating enhanced model...")

        predictions = self.model.predict(test_ds)
        predicted_classes = np.argmax(predictions, axis=1)

        # Get top-2 predictions for additional analysis
        top_2_predictions = np.argsort(predictions, axis=1)[:, -2:]

        # Get true labels
        true_labels = []
        for _, labels in test_ds:
            true_labels.extend(labels.numpy())
        true_labels = np.array(true_labels)

        # Calculate metrics
        test_accuracy = np.mean(predicted_classes == true_labels)

        # Calculate top-2 accuracy manually
        top_2_accuracy = 0.0
        try:
            top_2_accuracy = np.mean(
                [true_label in top_2_pred for true_label, top_2_pred in zip(true_labels, top_2_predictions)])
        except:
            print("⚠️  Could not calculate top-2 accuracy")

        return test_accuracy, top_2_accuracy, predicted_classes, true_labels, predictions

    def plot_enhanced_training_history(self):
        """Plot enhanced training curves with available metrics"""
        # Check what metrics are available
        available_metrics = list(self.history.history.keys())
        has_top2 = any('top_2' in metric for metric in available_metrics)

        if has_top2:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 12))
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy', linewidth=2, color='blue')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy', linewidth=2, color='orange')
        ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Loss
        ax2.plot(self.history.history['loss'], label='Training Loss', linewidth=2, color='red')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2, color='purple')
        ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Top-2 Accuracy (if available)
        if has_top2:
            top2_train_key = [k for k in available_metrics if 'top_2' in k and 'val' not in k][0]
            top2_val_key = [k for k in available_metrics if 'top_2' in k and 'val' in k][0]

            ax3.plot(self.history.history[top2_train_key], label='Training Top-2 Accuracy', linewidth=2, color='green')
            ax3.plot(self.history.history[top2_val_key], label='Validation Top-2 Accuracy', linewidth=2, color='cyan')
            ax3.set_title('Top-2 Accuracy', fontsize=14, fontweight='bold')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Top-2 Accuracy')
            ax3.legend()
            ax3.grid(True, alpha=0.3)

            # Model information
            ax4.text(0.5, 0.5,
                     'Enhanced Plant Disease\nClassification Model\n\n6 Disease Classes:\n• Healthy\n• Bacterial Blight\n• Brown Spot\n• Leaf Blast\n• Powdery Mildew\n• Rust',
                     horizontalalignment='center', verticalalignment='center',
                     transform=ax4.transAxes, fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
            ax4.set_title('Model Information', fontsize=14, fontweight='bold')
            ax4.axis('off')

        plt.tight_layout()
        plt.show()

    def plot_enhanced_confusion_matrix(self, true_labels, predicted_classes):
        """Plot enhanced confusion matrix with better visualization"""
        cm = confusion_matrix(true_labels, predicted_classes)

        # Calculate percentages
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        plt.figure(figsize=(12, 10))

        # Create annotations that show both count and percentage
        annotations = []
        for i in range(cm.shape[0]):
            row = []
            for j in range(cm.shape[1]):
                row.append(f'{cm[i, j]}\n({cm_percent[i, j]:.1f}%)')
            annotations.append(row)

        sns.heatmap(cm, annot=annotations, fmt='', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names,
                    cbar_kws={'label': 'Number of Predictions'})

        plt.title('Enhanced Plant Disease Classification - Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

        return cm

    def generate_enhanced_classification_report(self, true_labels, predicted_classes):
        """Generate detailed classification report with disease-specific insights"""
        report = classification_report(
            true_labels,
            predicted_classes,
            target_names=self.class_names,
            output_dict=True
        )

        print("\n📊 Enhanced Classification Report:")
        print("=" * 70)

        for class_name in self.class_names:
            metrics = report[class_name]
            print(f"\n🦠 {class_name}:")
            print(f"  Precision: {metrics['precision']:.3f} (How often predictions are correct)")
            print(f"  Recall:    {metrics['recall']:.3f} (How often actual cases are caught)")
            print(f"  F1-Score:  {metrics['f1-score']:.3f} (Overall performance)")

            # Add disease-specific insights
            if class_name in self.disease_info:
                severity = self.disease_info[class_name]['severity']
                if metrics['recall'] < 0.8 and severity in ['High', 'Moderate to High']:
                    print(f"  ⚠️  Warning: Low recall for {severity.lower()} severity disease")

        print(f"\n📈 Overall Performance:")
        print(f"  Accuracy:     {report['accuracy']:.3f}")
        print(f"  Macro Avg F1: {report['macro avg']['f1-score']:.3f}")
        print(f"  Weighted F1:  {report['weighted avg']['f1-score']:.3f}")

    def predict_single_image(self, image_path):
        """Predict disease for a single plant image"""
        try:
            # Load and preprocess image
            img = tf.keras.utils.load_img(image_path, target_size=(self.img_height, self.img_width))
            img_array = tf.keras.utils.img_to_array(img)
            img_array = tf.expand_dims(img_array, 0)

            # Make prediction
            predictions = self.model.predict(img_array)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class_idx]

            predicted_disease = self.class_names[predicted_class_idx]

            # Get top 3 predictions
            top_3_idx = np.argsort(predictions[0])[-3:][::-1]
            top_3_predictions = [(self.class_names[idx], predictions[0][idx]) for idx in top_3_idx]

            result = {
                'predicted_disease': predicted_disease,
                'confidence': float(confidence),
                'top_3_predictions': top_3_predictions,
                'disease_info': self.disease_info.get(predicted_disease, {})
            }

            return result

        except Exception as e:
            print(f"❌ Error predicting image: {e}")
            return None

    def save_enhanced_model(self, model_path="enhanced_plant_disease_model.keras"):
        """Save the enhanced trained model"""
        try:
            self.model.save(model_path)
            print(f"💾 Enhanced model saved to: {model_path}")

            # Save enhanced model information
            import json
            model_info = {
                'class_names': self.class_names,
                'disease_info': self.disease_info,
                'img_height': self.img_height,
                'img_width': self.img_width,
                'num_classes': len(self.class_names),
                'model_type': 'Enhanced Plant Disease Classifier',
                'test_accuracy': getattr(self, 'test_accuracy', None),
                'top_2_accuracy': getattr(self, 'top_2_accuracy', None)
            }

            info_path = model_path.replace('.keras', '_info.json')
            with open(info_path, 'w') as f:
                json.dump(model_info, f, indent=2)
            print(f"📋 Enhanced model info saved to: {info_path}")

            return True
        except Exception as e:
            print(f"❌ Error saving enhanced model: {e}")
            return False


def main():
    """Enhanced main function for 6-class plant disease classification"""
    print("🌱 Enhanced Plant Disease Classification - 6 Classes")
    print("=" * 60)

    # Check if dataset exists
    dataset_path = "datasets/enhanced-plant-disease"
    if not Path(dataset_path).exists():
        print("❌ Enhanced dataset not found!")
        print(f"Expected location: {dataset_path}")
        print("Creating sample dataset structure...")

        # Create sample dataset structure
        classes = ['Healthy', 'Bacterial_Blight', 'Brown_Spot', 'Leaf_Blast', 'Powdery_Mildew', 'Rust']
        Path(dataset_path).mkdir(parents=True, exist_ok=True)
        for class_name in classes:
            (Path(dataset_path) / class_name).mkdir(exist_ok=True)
            print(f"📁 Created directory: {class_name}")

        print("\n📝 Please add plant disease images to each folder:")
        for class_name in classes:
            print(f"   {dataset_path}/{class_name}/")
        print("\nRecommended: 200+ images per class for good performance")
        return

    # Initialize enhanced classifier
    classifier = EnhancedPlantDiseaseClassifier()

    # Load data
    try:
        train_ds, val_ds = classifier.load_and_preprocess_data(dataset_path)

        # Create test set from validation
        val_batches = tf.data.experimental.cardinality(val_ds)
        test_ds = val_ds.take(val_batches // 3)
        val_ds = val_ds.skip(val_batches // 3)

        num_classes = len(classifier.class_names)
        print(f"✅ Enhanced dataset loaded: {num_classes} classes")

        if num_classes < 5:
            print("⚠️  Warning: Less than 5 classes found. For best results, ensure all 6 disease classes are present.")

    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return

    # Build enhanced model
    model = classifier.build_enhanced_model(num_classes)
    print(f"✅ Enhanced model built with {model.count_params():,} parameters")

    # Train enhanced model
    print("\n🚀 Training enhanced model...")
    history = classifier.train_enhanced_model(train_ds, val_ds, epochs=25)

    # Fine-tuning
    try:
        print("\n🔧 Fine-tuning enhanced model...")
        classifier.fine_tune_enhanced_model(train_ds, val_ds, epochs=10)
    except Exception as e:
        print(f"⚠️  Fine-tuning skipped due to error: {e}")

    # Enhanced evaluation
    print("\n📊 Evaluating enhanced model...")
    test_accuracy, top_2_accuracy, predicted_classes, true_labels, predictions = classifier.evaluate_enhanced_model(
        test_ds)

    print(f"\n✅ Final Results:")
    print(f"   Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
    print(f"   Top-2 Accuracy: {top_2_accuracy:.4f} ({top_2_accuracy * 100:.2f}%)")

    # Store results for saving
    classifier.test_accuracy = test_accuracy
    classifier.top_2_accuracy = top_2_accuracy

    # Generate enhanced visualizations
    print("\n📈 Generating enhanced results...")

    # Training history
    classifier.plot_enhanced_training_history()

    # Enhanced confusion matrix
    cm = classifier.plot_enhanced_confusion_matrix(true_labels, predicted_classes)

    # Enhanced classification report
    classifier.generate_enhanced_classification_report(true_labels, predicted_classes)

    # Save enhanced model
    print("\n💾 Saving enhanced trained model...")
    classifier.save_enhanced_model("enhanced_plant_disease_model.keras")

    # Agricultural impact assessment
    print("\n🌾 Enhanced Agricultural Impact Assessment:")
    print("-" * 50)
    if test_accuracy > 0.85:
        print("✅ Enhanced model suitable for agricultural deployment")
        print(f"   Multi-disease detection rate: {test_accuracy * 100:.1f}%")
        print(f"   Top-2 accuracy: {top_2_accuracy * 100:.1f}%")
        print("   Recommended for comprehensive field trials")
    elif test_accuracy > 0.75:
        print("⚠️  Enhanced model shows promise but needs improvement")
        print("   Consider more training data or extended fine-tuning")
    else:
        print("❌ Enhanced model requires significant improvement")
        print("   Increase dataset size and training duration")

    # Disease-specific recommendations
    print(f"\n🔬 Disease Detection Capabilities:")
    for i, class_name in enumerate(classifier.class_names):
        class_accuracy = cm[i, i] / cm[i, :].sum() if cm[i, :].sum() > 0 else 0
        print(f"   {class_name}: {class_accuracy * 100:.1f}% detection rate")

    print(f"\n🎉 Enhanced Plant Disease Classification Completed!")
    print(f"Final Performance: {test_accuracy * 100:.2f}% accuracy across {num_classes} disease classes")
    print(f"💾 Enhanced model saved to: enhanced_plant_disease_model.keras")


if __name__ == "__main__":
    main()