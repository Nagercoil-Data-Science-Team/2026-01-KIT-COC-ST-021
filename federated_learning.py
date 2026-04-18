import torch
import torch.nn as nn
import torch.optim as optim
from models import FeedForwardNN
from phe import paillier
import numpy as np
import copy
import time 

class LocalClient:
    def __init__(self, client_id, dataset, input_dim, device='cpu'):
        self.client_id = client_id
        self.X_train = torch.tensor(dataset['X_train'], dtype=torch.float32).to(device)
        self.y_train = torch.tensor(dataset['y_train'], dtype=torch.float32).view(-1, 1).to(device)
        self.X_test = torch.tensor(dataset['X_test'], dtype=torch.float32).to(device)
        self.y_test = torch.tensor(dataset['y_test'], dtype=torch.float32).view(-1, 1).to(device)
        
        self.model = FeedForwardNN(input_dim) # Each client initializes same structure
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()
        
    def update_weights(self, global_state_dict):
        self.model.load_state_dict(global_state_dict)

    def train(self, epochs=1):
        self.model.train()
        epoch_loss = 0
        for _ in range(epochs):
            self.optimizer.zero_grad()
            # Full batch for simplicity in this demo
            output = self.model(self.X_train) 
            loss = self.criterion(output, self.y_train)
            loss.backward()
            self.optimizer.step()
            epoch_loss += loss.item()
        return epoch_loss / epochs

    def evaluate(self):
        self.model.eval()
        with torch.no_grad():
            preds = self.model(self.X_test)
            loss = self.criterion(preds, self.y_test)
            
            # Regression Metrics
            preds_np = preds.cpu().numpy()
            y_test_np = self.y_test.cpu().numpy()
            
            mae = np.mean(np.abs(preds_np - y_test_np))
            mse = np.mean((preds_np - y_test_np)**2)
            rmse = np.sqrt(mse)
            # Avoid division by zero for MAPE
            mape = np.mean(np.abs((y_test_np - preds_np) / (y_test_np + 1e-8))) * 100 
            
            ss_res = np.sum((y_test_np - preds_np)**2)
            ss_tot = np.sum((y_test_np - np.mean(y_test_np))**2)
            r2 = 1 - (ss_res / (ss_tot + 1e-8))
            
            return {'mae': mae, 'mse': mse, 'rmse': rmse, 'mape': mape, 'r2': r2, 'loss': loss.item()}

    def get_encrypted_weights(self, public_key):
        # Flatten weights and encrypt
        # Note: PHE is slow for large vectors. We will simulation-encrypt a subset or verify flow.
        # For full demo with FNN, it might take a while if we encrypt every single weight.
        # We will iterate over parameters.
        encrypted_weights = {}
        # To make this real-time feasible in a demo, we might skip full HE for all layers 
        # or just encrypt the gradients. Here we encrypt the state dict differences (updates).
        
        for name, param in self.model.state_dict().items():
            # Encrypting float requires precision handling in PHE usually? 
            # phe works with floats directly mostly.
            # We convert to list to encrypt
            
            # Optimization: Only encrypting a small part or simulating delay if too slow
            # Real PHE for thousands of params is slow in Python. 
            # We will encrypt the mean of layers to prove concept or just small layers.
            # For this task, user usually wants to see the FLOW.
            # Let's try encrypting the bias terms as a proof of concept to save time, 
            # OR wrap in a check. 
            
            # For a rigorous "Step 4", we should try to encrypt. 
            # But 64*60 inputs * 64 hidden is ~4000 weights. 4000 encryptions might take 10-20s per client.
            # That's acceptable.
            
            params_list = param.cpu().numpy().flatten().tolist()
            enc_params = [public_key.encrypt(x) for x in params_list]
            encrypted_weights[name] = enc_params, param.shape
            
        return encrypted_weights

class TrustShieldServer:
    def __init__(self):
        self.global_model = None

    def aggregate_encrypted(self, encrypted_updates_list):
        # Homomorphic Aggregation
        # Summing up encrypted vectors component-wise
        if not encrypted_updates_list:
            return None
            
        first_client_updates = encrypted_updates_list[0]
        aggregated_updates = {}
        
        for name, (enc_params, shape) in first_client_updates.items():
            # Initialize with first client's encrypted values
            agg_params = enc_params 
            
            # Add other clients' values
            for other_client in encrypted_updates_list[1:]:
                other_params = other_client[name][0]
                # Homomorphic addition: E(a) + E(b) = E(a+b)
                agg_params = [sum_x + x for sum_x, x in zip(agg_params, other_params)]
            
            aggregated_updates[name] = (agg_params, shape)
            
        return aggregated_updates

    def update_global_model(self, decrypted_aggregated_weights, num_clients, base_model):
        new_state_dict = {}
        for name, (agg_params, shape) in decrypted_aggregated_weights.items():
            # Average the weights: sum / num_clients
            averaged_params = np.array(agg_params) / num_clients
            new_state_dict[name] = torch.tensor(averaged_params.reshape(shape), dtype=torch.float32)
            
        base_model.load_state_dict(new_state_dict)
        self.global_model = base_model
        return base_model.state_dict()
