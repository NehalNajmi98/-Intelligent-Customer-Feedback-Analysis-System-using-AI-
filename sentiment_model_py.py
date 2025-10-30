"""
Sentiment Analysis Module using BERT and LSTM
Implements multiple models for customer feedback sentiment classification
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer, BertForSequenceClassification,
    AdamW, get_linear_schedule_with_warmup
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import joblib
import warnings
warnings.filterwarnings('ignore')


class FeedbackDataset(Dataset):
    """PyTorch Dataset for feedback data"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class BERTSentimentClassifier:
    """BERT-based sentiment classifier"""
    
    def __init__(self, num_classes=3, model_name='bert-base-uncased'):
        self.num_classes = num_classes
        self.model_name = model_name
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_classes
        ).to(self.device)
        
        self.label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        self.reverse_label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
    
    def prepare_data(self, texts, labels, batch_size=16, max_length=128):
        """Prepare data loaders"""
        
        # Convert labels to numeric
        numeric_labels = [self.reverse_label_map[label] for label in labels]
        
        # Create dataset
        dataset = FeedbackDataset(texts, numeric_labels, self.tokenizer, max_length)
        
        # Create data loader
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        return loader
    
    def train(self, train_texts, train_labels, val_texts, val_labels, 
              epochs=3, batch_size=16, learning_rate=2e-5):
        """Train the model"""
        
        print(f"\nTraining BERT model for {epochs} epochs...")
        
        # Prepare data
        train_loader = self.prepare_data(train_texts, train_labels, batch_size)
        val_loader = self.prepare_data(val_texts, val_labels, batch_size)
        
        # Optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )
        
        # Training loop
        best_val_acc = 0
        history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Training
            self.model.train()
            train_loss = 0
            
            for batch in tqdm(train_loader, desc="Training"):
                optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                train_loss += loss.item()
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            
            avg_train_loss = train_loss / len(train_loader)
            
            # Validation
            val_loss, val_acc = self.evaluate(val_loader)
            
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            print(f"Train Loss: {avg_train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'models/bert_sentiment_best.pt')
                print("✓ Model saved!")
        
        return history
    
    def evaluate(self, data_loader):
        """Evaluate model"""
        
        self.model.eval()
        total_loss = 0
        predictions = []
        true_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                total_loss += outputs.loss.item()
                
                preds = torch.argmax(outputs.logits, dim=1)
                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(data_loader)
        accuracy = accuracy_score(true_labels, predictions)
        
        return avg_loss, accuracy
    
    def predict(self, texts, batch_size=16):
        """Predict sentiments for new texts"""
        
        self.model.eval()
        predictions = []
        probabilities = []
        
        # Create dummy labels for dataset
        dummy_labels = [0] * len(texts)
        data_loader = self.prepare_data(texts, ['negative'] * len(texts), batch_size)
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                
                probs = torch.softmax(outputs.logits, dim=1)
                preds = torch.argmax(outputs.logits, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        # Convert to sentiment labels
        sentiment_labels = [self.label_map[pred] for pred in predictions]
        
        return sentiment_labels, probabilities
    
    def get_detailed_metrics(self, true_labels, predictions):
        """Calculate detailed metrics"""
        
        # Convert to numeric if needed
        if isinstance(true_labels[0], str):
            true_labels_numeric = [self.reverse_label_map[label] for label in true_labels]
            predictions_numeric = [self.reverse_label_map[pred] for pred in predictions]
        else:
            true_labels_numeric = true_labels
            predictions_numeric = predictions
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels_numeric, predictions_numeric)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels_numeric, predictions_numeric, average='weighted'
        )
        
        print("\n" + "="*60)
        print("MODEL EVALUATION METRICS")
        print("="*60)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        
        print("\nDetailed Classification Report:")
        print(classification_report(
            true_labels_numeric, predictions_numeric,
            target_names=['Negative', 'Neutral', 'Positive']
        ))
        
        # Confusion matrix
        cm = confusion_matrix(true_labels_numeric, predictions_numeric)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Negative', 'Neutral', 'Positive'],
                    yticklabels=['Negative', 'Neutral', 'Positive'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }


def train_sentiment_model(data_path='data/processed/customer_feedback_clean.csv'):
    """Main function to train sentiment model"""
    
    print("="*60)
    print("SENTIMENT ANALYSIS MODEL TRAINING")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_csv(data_path)
    
    # Use original text for better performance
    texts = df['original_text'].values
    labels = df['sentiment'].values
    
    print(f"Total samples: {len(texts)}")
    print(f"Sentiment distribution:\n{pd.Series(labels).value_counts()}")
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.3, random_state=42, stratify=labels
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"\nTrain set: {len(X_train)}")
    print(f"Val set: {len(X_val)}")
    print(f"Test set: {len(X_test)}")
    
    # Initialize and train model
    classifier = BERTSentimentClassifier()
    
    # Train (use fewer epochs for demo, increase for production)
    history = classifier.train(
        X_train, y_train,
        X_val, y_val,
        epochs=2,  # Increase to 3-4 for better results
        batch_size=16,
        learning_rate=2e-5
    )
    
    # Evaluate on test set
    print("\n" + "="*60)
    print("FINAL EVALUATION ON TEST SET")
    print("="*60)
    
    predictions, probabilities = classifier.predict(X_test)
    metrics = classifier.get_detailed_metrics(y_test, predictions)
    
    # Save model and tokenizer
    classifier.model.save_pretrained('models/bert_sentiment_model')
    classifier.tokenizer.save_pretrained('models/bert_sentiment_model')
    
    # Save label mapping
    joblib.dump({
        'label_map': classifier.label_map,
        'reverse_label_map': classifier.reverse_label_map,
        'metrics': metrics
    }, 'models/sentiment_model_config.pkl')
    
    print("\n✓ Model and configuration saved!")
    
    return classifier, metrics


if __name__ == "__main__":
    import os
    os.makedirs('models', exist_ok=True)
    
    classifier, metrics = train_sentiment_model()
