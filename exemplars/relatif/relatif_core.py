import torch
import numpy as np
from tqdm import tqdm

class ExactRelatIFCalculator:
    def __init__(self, model, tokenizer, device, target_layer_names=None, damping=1e-3):
        """
        model: HuggingFace Sequence Classification Model
        tokenizer: Corresponding tokenizer
        target_layer_names: List of strings to match layer parameter names.
                            Defaults to ['classifier']
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.damping = damping
        self.target_layer_names = target_layer_names if target_layer_names else ['classifier']
        
        self.model.eval()
        self.model.to(self.device)
        
        # Store inverse hessian and train s_test vectors
        self.inv_hessian = None
        self.train_s_vectors = []
        self.train_s_norms = []

    def _get_target_params(self):
        """Yields parameters that match the target layer names."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and any(t_name in name for t_name in self.target_layer_names):
                yield param

    def _compute_single_gradient(self, text1, text2=None, label=None):
        """Computes the flattened gradient vector for a single sample."""
        self.model.zero_grad(set_to_none=True)
        
        # Format input depending on whether it's pairs or single texts
        if text2 is not None:
            inputs = self.tokenizer(text1, text2, return_tensors="pt", padding=True, truncation=True).to(self.device)
        else:
            inputs = self.tokenizer(text1, return_tensors="pt", padding=True, truncation=True).to(self.device)
            
        labels = torch.tensor([label]).to(self.device)
        outputs = self.model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()
        
        grads = []
        for param in self._get_target_params():
            if param.grad is not None:
                grads.append(param.grad.detach().clone().view(-1))
                
        self.model.zero_grad(set_to_none=True)
        return torch.cat(grads) if grads else None

    def compute_inverse_hessian(self, train_texts1, train_texts2, train_labels, batch_size=1) -> None:
        """
        Computes the empirical Fisher Information Matrix (approximation of Hessian)
        and stores its inverse.
        """
        print(f"Computing exact Inverse Hessian for {len(train_labels)} training examples...")
        
        # Determine parameter size
        total_params = sum(p.numel() for p in self._get_target_params())
        print(f"Target parameter count for Exact IHVP: {total_params}")
        
        # Initialize empirical Fisher F matrix
        F = torch.zeros((total_params, total_params), device=self.device, dtype=torch.float32)
        
        # Iterating sample by sample because we need per-sample gradients
        # (Though technically it can be done with backpack or functorch, a loop is safer and simpler here)
        num_samples = len(train_labels)
        for i in tqdm(range(num_samples), desc="Building Empirical Fisher Matrix"):
            t1 = train_texts1[i]
            t2 = train_texts2[i] if train_texts2 is not None else None
            lbl = train_labels[i]
            
            g_i = self._compute_single_gradient(t1, t2, lbl)
            if g_i is not None:
                F += torch.outer(g_i, g_i)
                
        # Average it
        F /= num_samples
        
        # Add damping factor lambda * I
        damping_matrix = self.damping * torch.eye(total_params, device=self.device, dtype=torch.float32)
        H_approx = F + damping_matrix
        
        print("Inverting Inverse Hessian via pseudo-inverse...")
        self.inv_hessian = torch.linalg.pinv(H_approx)
        print("Inverse Hessian ready.")

    def precompute_train_s_vectors(self, train_texts1, train_texts2, train_labels):
        """
        Computes s_train = H^{-1} g_train and ||s_train|| for each training example.
        We precompute this because it doesn't depend on the test queries!
        """
        print(f"Precomputing s_train vectors for {len(train_labels)} training examples...")
        self.train_s_vectors = []
        self.train_s_norms = []
        
        for i in tqdm(range(len(train_labels)), desc="Precomputing s_train"):
            t1 = train_texts1[i]
            t2 = train_texts2[i] if train_texts2 is not None else None
            lbl = train_labels[i]
            
            g_i = self._compute_single_gradient(t1, t2, lbl)
            if g_i is not None:
                # s_train = H^{-1} * g_i
                s_vector = torch.matmul(self.inv_hessian, g_i)
                self.train_s_vectors.append(s_vector)
                
                # norm calculation constraint
                s_norm = torch.linalg.norm(s_vector)
                
                # Fallback to avoid div by zero
                if s_norm.item() == 0:
                    s_norm = torch.tensor(1e-8, device=self.device)
                self.train_s_norms.append(s_norm)
            else:
                self.train_s_vectors.append(None)
                self.train_s_norms.append(None)

    def compute_relatif_matrix(self, test_texts1, test_texts2, test_labels):
        """
        Computes RelatIF for each test point against all precomputed training points.
        Returns final numpy matrix of shape (num_train, num_test)
        """
        num_train = len(self.train_s_vectors)
        num_test = len(test_labels)
        
        score_matrix = np.zeros((num_train, num_test))
        
        print(f"Computing RelatIF scores for {num_test} test scenarios...")
        for j in tqdm(range(num_test), desc="Scoring Test Points"):
            test_t1 = test_texts1[j]
            test_t2 = test_texts2[j] if test_texts2 is not None else None
            test_lbl = test_labels[j]
            
            g_test = self._compute_single_gradient(test_t1, test_t2, test_lbl)
            
            if g_test is not None:
                # We can score all train points efficiently since we have g_test and s_train
                # score = g_test^T s_train / ||s_train||
                for i in range(num_train):
                    s_train = self.train_s_vectors[i]
                    s_norm = self.train_s_norms[i]
                    if s_train is not None:
                        score = torch.dot(g_test, s_train).item() / s_norm.item()
                        score_matrix[i, j] = score
        
        return score_matrix
