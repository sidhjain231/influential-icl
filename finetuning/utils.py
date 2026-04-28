from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support
from evaluate import load
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

metric = load("f1")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    return metric.compute(references=labels, predictions=predictions)

def plot_confusion_matrix(trainer, test_dataset):
        """Generate and save confusion matrix"""
        predictions = trainer.predict(test_dataset)
        y_pred = np.argmax(predictions.predictions, axis=1)
        y_true = predictions.label_ids
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not Paraphrase', 'Paraphrase'],
                   yticklabels=['Not Paraphrase', 'Paraphrase'])
        plt.title('Confusion Matrix - BERT QNLI')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('qnli_confusion_matrix_trial_2.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm

def plot_confusion_matrix_2(trainer, test_dataset):
    """Generate and save confusion matrix for MNLI dataset"""
    predictions = trainer.predict(test_dataset)
    y_pred = np.argmax(predictions.predictions, axis=1)
    y_true = predictions.label_ids

    cm = confusion_matrix(y_true, y_pred)
    
    # MNLI label names (0: Paraphrase, 1: neutral, 2: contradiction)
    labels = ['Paraphrase', 'Neutral', 'Contradiction']

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix - BERT MNLI')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('mnli_confusion_matrix_2.png', dpi=300, bbox_inches='tight')
    plt.show()

    return cm


def compute_metrics_2(eval_pred):
    """Compute accuracy and F1 score"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted'
    )
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }
    
def plot_confusion_matrix_paws(trainer, test_dataset):
        """Generate and save confusion matrix"""
        predictions = trainer.predict(test_dataset)
        y_pred = np.argmax(predictions.predictions, axis=1)
        y_true = predictions.label_ids
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not Paraphrase', 'Paraphrase'],
                   yticklabels=['Not Paraphrase', 'Paraphrase'])
        plt.title('Confusion Matrix - BERT PAWS')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('paws_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm