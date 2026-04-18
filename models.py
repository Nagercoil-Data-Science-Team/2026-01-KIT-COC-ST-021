import torch
import torch.nn as nn

class FeedForwardNN(nn.Module):
    def __init__(self, input_size, hidden_size=128, output_size=1):
        super(FeedForwardNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)
        
    def forward(self, x):
        x = x.view(x.size(0), -1) # Flatten: (Batch, Seq, Feat) -> (Batch, Seq*Feat)
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out

def get_model(input_dim):
    # input_dim will be sequence_length * num_features
    # We flatten the input sequence for FNN
    return FeedForwardNN(input_dim)
