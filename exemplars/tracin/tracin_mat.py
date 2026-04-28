import torch
import numpy as np
from tqdm import tqdm
from transformers import BertTokenizer, BertForSequenceClassification


class TracIn_QNLI:
    def __init__(self, weight_paths, train_pairs, train_labels, test_pairs, test_labels, device):
        """
        train_pairs / test_pairs: List of (question, sentence) tuples
        train_labels / test_labels: Corresponding labels (0 or 1 for entailment)
        """
        self.weight_paths = weight_paths
        self.train_pairs = train_pairs
        self.train_labels = train_labels
        self.test_pairs = test_pairs
        self.test_labels = test_labels
        self.tokenizer = None
        self.model = None
        self.device = device

    def compute_grad(self, question, sentence, label):
        all_grads = []
        inputs = self.tokenizer(question, sentence, return_tensors="pt", padding=True, truncation=True).to(self.device)
        labels = torch.tensor([label]).to(self.device)
        outputs = self.model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()

        num_layers = 12
        for name, param in self.model.named_parameters():
            if param.requires_grad and ('fc' in name or any(f"layer.{i}" in name for i in range(num_layers))):
                all_grads.append(param.grad.clone().half())
        self.model.zero_grad()
        return all_grads

    def tracin_score(self, grads_train, grads_test, step_size):
        score = sum(torch.sum(gt * gz).item() for gt, gz in zip(grads_train, grads_test))
        return step_size * score / len(grads_train)

    def compute_tracin_matrix(self):
        final_score_matrix = np.zeros((len(self.train_pairs), len(self.test_pairs)))

        for weight_path in self.weight_paths:
            self.tokenizer = BertTokenizer.from_pretrained(weight_path)
            self.model = BertForSequenceClassification.from_pretrained(weight_path)
            self.model.eval()
            self.model.to(self.device)

            score_matrix = np.zeros((len(self.train_pairs), len(self.test_pairs)))
            batch_size = 150

            for i in tqdm(range(0, len(self.train_pairs), batch_size), desc=f"Processing {weight_path}"):
                batch_pairs = self.train_pairs[i:i + batch_size]
                batch_labels = self.train_labels[i:i + batch_size]
                batch_grads = []

                for (question, sentence), label in zip(batch_pairs, batch_labels):
                    grad = self.compute_grad(question, sentence, label)
                    batch_grads.append(grad)

                for j, ((test_q, test_s), test_label) in enumerate(zip(self.test_pairs, self.test_labels)):
                    test_grad = self.compute_grad(test_q, test_s, test_label)
                    for k in range(len(batch_grads)):
                        train_grad = batch_grads[k]
                        score = self.tracin_score(train_grad, test_grad, 1e-3)
                        score_matrix[i + k, j] = score

            np.save(f'{weight_path}_tracin_qnli.npy', score_matrix)
            final_score_matrix += score_matrix

        return final_score_matrix 

class TracIn_MNLI:
    def __init__(self, weight_paths, train_pairs, train_labels, test_pairs, test_labels, device):
        """
        TracIn for MNLI dataset.

        train_pairs / test_pairs: List of (premise, hypothesis) tuples
        train_labels / test_labels: Corresponding labels (0 = entailment, 1 = neutral, 2 = contradiction)
        """
        self.weight_paths = weight_paths
        self.train_pairs = train_pairs
        self.train_labels = train_labels
        self.test_pairs = test_pairs
        self.test_labels = test_labels
        self.tokenizer = None
        self.model = None
        self.device = device

    def compute_grad(self, premise, hypothesis, label):
        all_grads = []
        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        labels = torch.tensor([label]).to(self.device)
        outputs = self.model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()

        num_layers = 12
        for name, param in self.model.named_parameters():
            if param.requires_grad and ('fc' in name or any(f"layer.{i}" in name for i in range(num_layers))):
                all_grads.append(param.grad.clone().half())

        self.model.zero_grad()
        return all_grads

    def tracin_score(self, grads_train, grads_test, step_size):
        score = sum(torch.sum(gt * gz).item() for gt, gz in zip(grads_train, grads_test))
        return step_size * score / len(grads_train)

    def compute_tracin_matrix(self):
        final_score_matrix = np.zeros((len(self.train_pairs), len(self.test_pairs)))

        for weight_path in self.weight_paths:
            self.tokenizer = BertTokenizer.from_pretrained(weight_path)
            self.model = BertForSequenceClassification.from_pretrained(weight_path)
            self.model.eval()
            self.model.to(self.device)

            score_matrix = np.zeros((len(self.train_pairs), len(self.test_pairs)))
            batch_size = 150

            for i in tqdm(range(0, len(self.train_pairs), batch_size), desc=f"Processing {weight_path}"):
                batch_pairs = self.train_pairs[i:i + batch_size]
                batch_labels = self.train_labels[i:i + batch_size]
                batch_grads = []

                for (premise, hypothesis), label in zip(batch_pairs, batch_labels):
                    grad = self.compute_grad(premise, hypothesis, label)
                    batch_grads.append(grad)

                for j, ((test_premise, test_hypo), test_label) in enumerate(zip(self.test_pairs, self.test_labels)):
                    test_grad = self.compute_grad(test_premise, test_hypo, test_label)
                    for k in range(len(batch_grads)):
                        train_grad = batch_grads[k]
                        score = self.tracin_score(train_grad, test_grad, 1e-3)
                        score_matrix[i + k, j] = score

            np.save(f'{weight_path}_tracin_mnli.npy', score_matrix)
            final_score_matrix += score_matrix

        return final_score_matrix
    
class TracIn_BOOLQ:
    def __init__(self, weight_paths, train_pairs, train_labels, test_pairs, test_labels, device):
        """
        TracIn for BoolQ dataset.

        train_pairs / test_pairs: List of (question, passage) tuples
        train_labels / test_labels: Corresponding labels (True/False -> 1/0)
        """
        self.weight_paths = weight_paths
        self.train_pairs = train_pairs
        self.train_labels = [int(lbl) for lbl in train_labels]
        self.test_pairs = test_pairs
        self.test_labels = [int(lbl) for lbl in test_labels]
        self.tokenizer = None
        self.model = None
        self.device = device

    def compute_grad(self, question, passage, label):
        all_grads = []
        inputs = self.tokenizer(
            question,
            passage,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        labels = torch.tensor([label]).to(self.device)
        outputs = self.model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()

        num_layers = 12
        for name, param in self.model.named_parameters():
            if param.requires_grad and ('fc' in name or any(f"layer.{i}" in name for i in range(num_layers))):
                all_grads.append(param.grad.clone().half())

        self.model.zero_grad()
        return all_grads

    def tracin_score(self, grads_train, grads_test, step_size):
        score = sum(torch.sum(gt * gz).item() for gt, gz in zip(grads_train, grads_test))
        return step_size * score / len(grads_train)

    def compute_tracin_matrix(self):
        final_score_matrix = np.zeros((len(self.train_pairs), len(self.test_pairs)))

        for weight_path in self.weight_paths:
            self.tokenizer = BertTokenizer.from_pretrained(weight_path)
            self.model = BertForSequenceClassification.from_pretrained(weight_path)
            self.model.eval()
            self.model.to(self.device)

            score_matrix = np.zeros((len(self.train_pairs), len(self.test_pairs)))
            batch_size = 150

            for i in tqdm(range(0, len(self.train_pairs), batch_size), desc=f"Processing {weight_path}"):
                batch_pairs = self.train_pairs[i:i + batch_size]
                batch_labels = self.train_labels[i:i + batch_size]
                batch_grads = []

                for (question, passage), label in zip(batch_pairs, batch_labels):
                    grad = self.compute_grad(question, passage, label)
                    batch_grads.append(grad)

                for j, ((test_q, test_passage), test_label) in tqdm(enumerate(zip(self.test_pairs, self.test_labels))):
                    test_grad = self.compute_grad(test_q, test_passage, test_label)
                    for k in range(len(batch_grads)):
                        train_grad = batch_grads[k]
                        score = self.tracin_score(train_grad, test_grad, 1e-3)
                        score_matrix[i + k, j] = score

            np.save('path_to_save_tracin_matrix_checkpoint.npy', score_matrix)
            final_score_matrix += score_matrix

        return final_score_matrix
    
class TracIn_QQP:
    def __init__(self, weight_paths, train_pairs, train_labels, test_pairs, test_labels, device):
        """
        TracIn for QQP dataset.

        train_pairs / test_pairs: List of (text1, text2) tuples
        train_labels / test_labels: Corresponding labels (0 = not duplicate, 1 = duplicate)
        """
        self.weight_paths = weight_paths
        self.train_pairs = train_pairs
        self.train_labels = [int(lbl) for lbl in train_labels]
        self.test_pairs = test_pairs
        self.test_labels = [int(lbl) for lbl in test_labels]
        self.tokenizer = None
        self.model = None
        self.device = device

    def compute_grad(self, text1, text2, label):
        """Compute gradient for one (text1, text2, label) sample."""
        all_grads = []

        self.model.zero_grad(set_to_none=True)

        inputs = self.tokenizer(
            text1,
            text2,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        labels = torch.tensor([label]).to(self.device)
        outputs = self.model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()

        num_layers = 12
        for name, param in self.model.named_parameters():
            if param.requires_grad and ('classifier' in name or any(f"layer.{i}" in name for i in range(num_layers))):
                if param.grad is None:
                    continue
                all_grads.append(param.grad.detach().to(torch.float32).clone())

        self.model.zero_grad(set_to_none=True)
        return all_grads
    
    def tracin_score(self, grads_train, grads_test, step_size):
        """Compute TracIn score between a training sample and a test sample."""
        score = 0.0
        for gt, gz in zip(grads_train, grads_test):
            prod = torch.sum(gt.to(torch.float64) * gz.to(torch.float64))
            score += prod.item()
        return step_size * score / max(1, len(grads_train))

    def compute_tracin_matrix(self):
        """Compute full train-test TracIn influence matrix."""
        final_score_matrix = np.zeros((len(self.train_pairs), len(self.test_pairs)))

        for weight_path in self.weight_paths:
            self.tokenizer = BertTokenizer.from_pretrained(weight_path)
            self.model = BertForSequenceClassification.from_pretrained(weight_path)
            self.model.eval()
            self.model.to(self.device)

            score_matrix = np.zeros((len(self.train_pairs), len(self.test_pairs)))
            batch_size = 100

            for i in tqdm(range(0, len(self.train_pairs), batch_size), desc=f"Processing {weight_path}"):
                batch_pairs = self.train_pairs[i:i + batch_size]
                batch_labels = self.train_labels[i:i + batch_size]
                batch_grads = []

                # Compute grads for training samples in batch
                for (text1, text2), label in zip(batch_pairs, batch_labels):
                    grad = self.compute_grad(text1, text2, label)
                    batch_grads.append(grad)

                # Compute grads for test samples and score
                for j, ((test1, test2), test_label) in tqdm(enumerate(zip(self.test_pairs, self.test_labels)),
                                                           total=len(self.test_pairs), leave=False):
                    test_grad = self.compute_grad(test1, test2, test_label)
                    for k in range(len(batch_grads)):
                        train_grad = batch_grads[k]
                        score = self.tracin_score(train_grad, test_grad, 1e-3)
                        score_matrix[i + k, j] = score

            # Save matrix for this checkpoint
            np.save(
                'path_to_save_tracin_matrix_checkpoint.npy',
                score_matrix
            )
            final_score_matrix += score_matrix

        return final_score_matrix
    
class TracIn_AGNews:
    def __init__(self, weight_paths, train_texts, train_labels, test_texts, test_labels, device):
        """
        TracIn for AGNews dataset.

        train_texts / test_texts: List of single text strings
        train_labels / test_labels: Corresponding labels (0=World, 1=Sports, 2=Business, 3=Sci/Tech)
        """
        self.weight_paths = weight_paths
        self.train_texts = train_texts
        self.train_labels = [int(lbl) for lbl in train_labels]
        self.test_texts = test_texts
        self.test_labels = [int(lbl) for lbl in test_labels]
        self.tokenizer = None
        self.model = None
        self.device = device

    def compute_grad(self, text, label):
        """Compute gradient for one (text, label) sample."""
        all_grads = []
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        labels = torch.tensor([label]).to(self.device)
        outputs = self.model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()

        num_layers = 12
        for name, param in self.model.named_parameters():
            if param.requires_grad and (
                'classifier' in name or any(f"layer.{i}" in name for i in range(num_layers))
            ):
                all_grads.append(param.grad.clone().half())

        self.model.zero_grad()
        return all_grads

    def tracin_score(self, grads_train, grads_test, step_size):
        """Compute TracIn score between a training sample and a test sample."""
        score = sum(torch.sum(gt * gz).item() for gt, gz in zip(grads_train, grads_test))
        return step_size * score / len(grads_train)

    def compute_tracin_matrix(self):
        """Compute full train-test TracIn influence matrix."""
        final_score_matrix = np.zeros((len(self.train_texts), len(self.test_texts)))

        for weight_path in self.weight_paths:
            self.tokenizer = BertTokenizer.from_pretrained(weight_path)
            self.model = BertForSequenceClassification.from_pretrained(weight_path)
            self.model.eval()
            self.model.to(self.device)

            score_matrix = np.zeros((len(self.train_texts), len(self.test_texts)))
            batch_size = 200

            for i in tqdm(range(0, len(self.train_texts), batch_size), desc=f"Processing {weight_path}"):
                batch_texts = self.train_texts[i:i + batch_size]
                batch_labels = self.train_labels[i:i + batch_size]
                batch_grads = []

                # Compute grads for training samples in batch
                for text, label in zip(batch_texts, batch_labels):
                    grad = self.compute_grad(text, label)
                    batch_grads.append(grad)

                # Compute grads for test samples and score
                for j, (test_text, test_label) in tqdm(enumerate(zip(self.test_texts, self.test_labels)),
                                                       total=len(self.test_texts), leave=False):
                    test_grad = self.compute_grad(test_text, test_label)
                    for k in range(len(batch_grads)):
                        train_grad = batch_grads[k]
                        score = self.tracin_score(train_grad, test_grad, 1e-3)
                        score_matrix[i + k, j] = score

            # Save matrix for this checkpoint
            np.save(
                'path_to_save_tracin_matrix_checkpoint.npy',
                score_matrix
            )
            final_score_matrix += score_matrix

        return final_score_matrix
    
class TracInProcessor:
    def __init__(self, weight_paths, train_pairs, train_labels, test_pairs, test_labels, device, dataset_name):
        """
        A generic TracIn processor for paired-sequence classification tasks.

        train_pairs / test_pairs: List of (text1, text2) tuples.
        dataset_name: A string like 'qnli' or 'mnli' for saving results.
        """
        self.weight_paths = weight_paths
        self.train_pairs = train_pairs
        self.train_labels = train_labels
        self.test_pairs = test_pairs
        self.test_labels = test_labels
        self.device = device
        self.dataset_name = dataset_name
        self.tokenizer = None
        self.model = None

    def compute_grad(self, text1, text2, label):
        all_grads = []
        inputs = self.tokenizer(text1, text2, return_tensors="pt", padding=True, truncation=True).to(self.device)
        labels = torch.tensor([label]).to(self.device)
        
        outputs = self.model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()

        num_layers = 12
        for name, param in self.model.named_parameters():
            if param.requires_grad and ('fc' in name or any(f"layer.{i}" in name for i in range(num_layers))):
                all_grads.append(param.grad.clone().half())
        
        self.model.zero_grad()
        return all_grads

    def tracin_score(self, grads_train, grads_test, step_size):
        score = sum(torch.sum(gt * gz).item() for gt, gz in zip(grads_train, grads_test))
        return step_size * score / len(grads_train)

    def compute_tracin_matrix(self):
        final_score_matrix = np.zeros((len(self.train_pairs), len(self.test_pairs)))

        for weight_path in self.weight_paths:
            self.tokenizer = BertTokenizer.from_pretrained(weight_path)
            self.model = BertForSequenceClassification.from_pretrained(weight_path)
            self.model.eval()
            self.model.to(self.device)

            score_matrix = np.zeros((len(self.train_pairs), len(self.test_pairs)))
            batch_size = 150

            for i in tqdm(range(0, len(self.train_pairs), batch_size), desc=f"Processing {weight_path}"):
                batch_pairs = self.train_pairs[i:i + batch_size]
                batch_labels = self.train_labels[i:i + batch_size]
                batch_grads = []

                for (text1, text2), label in zip(batch_pairs, batch_labels):
                    grad = self.compute_grad(text1, text2, label)
                    batch_grads.append(grad)

                for j, ((test_text1, test_text2), test_label) in enumerate(zip(self.test_pairs, self.test_labels)):
                    test_grad = self.compute_grad(test_text1, test_text2, test_label)
                    for k in range(len(batch_grads)):
                        train_grad = batch_grads[k]
                        score = self.tracin_score(train_grad, test_grad, 1e-3)
                        score_matrix[i + k, j] = score
            
            np.save(f'{weight_path}_tracin_{self.dataset_name}.npy', score_matrix)
            final_score_matrix += score_matrix

        return final_score_matrix