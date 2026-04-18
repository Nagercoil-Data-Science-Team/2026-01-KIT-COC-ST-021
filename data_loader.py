import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

class DataLoader:
    def __init__(self, file_path, sequence_length=60, num_clients=5, target_col='Global_active_power'):
        self.file_path = file_path
        self.sequence_length = sequence_length
        self.num_clients = num_clients
        self.target_col = target_col
        self.scaler = MinMaxScaler()
        
    def load_and_preprocess(self):
        print("Loading data...")
        # Load data, parsing '?' as NaN
        df = pd.read_csv(self.file_path, sep=';', parse_dates={'datetime': ['Date', 'Time']}, 
                         infer_datetime_format=True, low_memory=False, na_values=['?'], index_col='datetime')
        
        # Handle missing values - forward fill then backward fill
        df.fillna(method='ffill', inplace=True)
        df.fillna(method='bfill', inplace=True)
        
        # Select numeric columns relevant for prediction
        cols = ['Global_active_power', 'Global_reactive_power', 'Voltage', 
                'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
        df = df[cols].astype(float)
        
        # Normalize
        print("Normalizing data...")
        scaled_data = self.scaler.fit_transform(df.values)
        self.scaled_df = pd.DataFrame(scaled_data, columns=cols, index=df.index)
        
        return self.scaled_df

    def create_sequences(self, data):
        X, y = [], []
        data_values = data.values
        target_idx = data.columns.get_loc(self.target_col)
        
        for i in range(len(data_values) - self.sequence_length):
            X.append(data_values[i:i+self.sequence_length])
            y.append(data_values[i+self.sequence_length, target_idx])
            
        return np.array(X), np.array(y)

    def get_client_data(self):
        if not hasattr(self, 'scaled_df'):
            self.load_and_preprocess()
            
        # We start with a subset for quick testing/simulation if the dataset is huge
        # Using first 50,000 rows for demonstration speed, user can change this
        data_subset = self.scaled_df.iloc[:50000] 
        
        print("Creating sequences...")
        X, y = self.create_sequences(data_subset)
        
        # Split into clients
        total_samples = len(X)
        samples_per_client = total_samples // self.num_clients
        
        clients_data = []
        for i in range(self.num_clients):
            start = i * samples_per_client
            end = (i + 1) * samples_per_client
            X_c, y_c = X[start:end], y[start:end]
            
            # Train/Test split for this client
            X_train, X_test, y_train, y_test = train_test_split(X_c, y_c, test_size=0.2, random_state=42, shuffle=False)
            clients_data.append({
                'id': i,
                'X_train': X_train,
                'y_train': y_train,
                'X_test': X_test,
                'y_test': y_test
            })
            
        return clients_data, self.scaler

if __name__ == "__main__":
    # Test
    dl = DataLoader('household_power_consumption.txt')
    clients, _ = dl.get_client_data()
    print(f"Created data for {len(clients)} clients.")
    print(f"Client 0 Train shape: {clients[0]['X_train'].shape}")
