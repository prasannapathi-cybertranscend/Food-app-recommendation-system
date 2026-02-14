import numpy as np
import random

class SimpleBPR:
    """A pure-numpy implementation of Bayesian Personalized Ranking (BPR)."""
    def __init__(self, n_users, n_items, factors=64, learning_rate=0.01, reg=0.01):
        self.user_factors = np.random.normal(scale=1./factors, size=(n_users, factors))
        self.item_factors = np.random.normal(scale=1./factors, size=(n_items, factors))
        self.lr = learning_rate
        self.reg = reg

    def fit(self, interactions, iterations=10):
        # interactions is a list of (u, i) tuples where u ordered i
        # We need a set for fast negative sampling
        pos_interactions = set(interactions)
        n_users, n_items = self.user_factors.shape[0], self.item_factors.shape[0]
        
        users_list = [u for u, i in interactions]
        
        for epoch in range(iterations):
            # Sample triplets (u, i, j)
            for _ in range(len(interactions)):
                u = random.choice(users_list)
                # Find positive items for this user
                user_pos_items = [it for us, it in interactions if us == u]
                if not user_pos_items: continue
                i = random.choice(user_pos_items)
                
                # Sample negative item j
                j = random.randint(0, n_items - 1)
                while (u, j) in pos_interactions:
                    j = random.randint(0, n_items - 1)
                
                # BPR Update
                x_ui = np.dot(self.user_factors[u], self.item_factors[i])
                x_uj = np.dot(self.user_factors[u], self.item_factors[j])
                x_uij = x_ui - x_uj
                
                # We want to maximize probabilities: P(i > j | u) = sigmoid(x_ui - x_uj)
                # Loss = -ln(sigmoid(x_uij)) + lambda|theta|^2
                # Gradient of -ln(sigmoid(x)) is -(1-sigmoid(x)) = sigmoid(-x) - 1 ? No.
                # sigmoid(-x) = 1 / (1 + exp(x))
                
                exp_neg_x = np.exp(-x_uij)
                grad_coef = exp_neg_x / (1.0 + exp_neg_x)
                
                # Update factors
                u_f = self.user_factors[u]
                i_f = self.item_factors[i]
                j_f = self.item_factors[j]
                
                self.user_factors[u] += self.lr * (grad_coef * (i_f - j_f) - self.reg * u_f)
                self.item_factors[i] += self.lr * (grad_coef * u_f - self.reg * i_f)
                self.item_factors[j] += self.lr * (grad_coef * (-u_f) - self.reg * j_f)
                
            print(f"Epoch {epoch+1}/{iterations} complete")

    def recommend(self, user_idx, N=10):
        scores = np.dot(self.item_factors, self.user_factors[user_idx])
        best_item_indices = np.argsort(scores)[::-1][:N]
        return best_item_indices, scores[best_item_indices]

    def similar_items(self, item_idx, N=10):
        # Cosine similarity
        norm = np.linalg.norm(self.item_factors, axis=1)
        # Avoid division by zero
        norm[norm == 0] = 1e-9
        similarity = np.dot(self.item_factors, self.item_factors[item_idx]) / (norm * norm[item_idx])
        best_indices = np.argsort(similarity)[::-1][:N]
        return best_indices, similarity[best_indices]
